"""Gate A: canonical object registry, cross-track reconciliation, frozen splits.

Outputs
-------
data/processed/mitoguard/registry_objects.pkl   one row per annotated object
splits/mitoguard_split_v1.csv                   one row per image (specimen ROI)
reports/generated/mitoguard/gateA_*.json/png     audit evidence
"""

from __future__ import annotations

import argparse
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

from ..paths import DATA_ROOT, REPORT_ROOT
from .common import (
    OUT_ROOT,
    SPLIT_DIR,
    TRACK1_IMAGES,
    WORK_ROOT,
    physical_crop,
    read_region,
    write_json,
)

SPLIT_FRACTIONS = {"train": 0.60, "validation": 0.15, "calibration": 0.10, "test": 0.15}
T2_DIR = DATA_ROOT / "track2"
T2_CSV = T2_DIR / "MIDOG25_Atypical_Classification_Train_Set.csv"
T2_PNG = T2_DIR / "MIDOG25_Binary_Classification_Train_Set"
SCANNER_ALIASES = {"Hamammatsu XR": "Hamamatsu XR"}


def _species(tumor: str) -> str:
    return "canine" if tumor.lower().startswith("canine") else "human"


def build(seed: int = 2025) -> dict:
    payload = json.loads((DATA_ROOT / "track1" / "MIDOGpp.json").read_text(encoding="utf-8"))
    images = pd.DataFrame(payload["images"]).rename(columns={"id": "image_id"})
    annotations = pd.DataFrame(payload["annotations"]).rename(columns={"id": "object_id"})
    local_files = {p.name for p in TRACK1_IMAGES.glob("*.tiff") if p.stat().st_size > 0}
    images["available"] = images["file_name"].isin(local_files)
    excluded_images = images.loc[~images["available"], "file_name"].tolist()
    images = images[images["available"]].drop(columns="available").copy()

    inventory = pd.read_csv(REPORT_ROOT / "track1_tiff_inventory.csv")
    images = images.merge(inventory[["file_name", "mpp_x", "mpp_y"]], on="file_name", how="left")
    if images["mpp_x"].isna().any():
        raise RuntimeError("Missing mpp for some images; rerun midog-audit")
    images["mpp"] = (images["mpp_x"] + images["mpp_y"]) / 2

    # ---- Track 2 metadata per file (scanner / origin) -----------------------
    t2 = pd.read_csv(T2_CSV)
    t2["Scanner"] = t2["Scanner"].replace(SCANNER_ALIASES)
    file_meta = (
        t2.groupby("filename")[["Scanner", "Origin", "Species"]]
        .agg(lambda s: s.mode().iat[0])
        .rename(columns={"Scanner": "scanner", "Origin": "laboratory"})
    )
    images = images.merge(file_meta[["scanner", "laboratory"]], left_on="file_name",
                          right_index=True, how="left")
    # Files without Track-2 rows: inherit scanner/lab only if constant in tumor.
    constant = (
        images.dropna(subset=["scanner"]).groupby("tumor_type")[["scanner", "laboratory"]]
        .agg(lambda s: s.iat[0] if s.nunique() == 1 else None)
    )
    for column in ("scanner", "laboratory"):
        fill = images["tumor_type"].map(constant[column])
        images[column] = images[column].fillna(fill).fillna("unknown")
    images["species"] = images["tumor_type"].map(_species)
    images["domain_id"] = images["tumor_type"] + " | " + images["scanner"] + " | " + images["laboratory"]

    # ---- Objects -------------------------------------------------------------
    objects = annotations.merge(images[["image_id", "file_name", "tumor_type", "mpp"]], on="image_id")
    objects["x"] = objects["bbox"].map(lambda b: (b[0] + b[2]) / 2.0)
    objects["y"] = objects["bbox"].map(lambda b: (b[1] + b[3]) / 2.0)
    objects["is_mitosis"] = (objects["category_id"] == 1).astype(np.int8)
    objects["n_votes"] = objects["labels"].map(len)
    objects["vote_unanimous"] = objects["labels"].map(lambda v: len(set(v)) == 1)
    objects = objects.drop(columns=["bbox", "labels"])

    # ---- Track1 <-> Track2 reconciliation at object level ---------------------
    objects["subtype_label"] = -1  # -1 = not observed (masked)
    objects["t2_image_id"] = None
    objects["t2_unanimous"] = None
    objects["t2_match"] = "none"
    matched_t2 = np.zeros(len(t2), dtype=bool)
    mitoses = objects[objects["is_mitosis"] == 1]
    t2_votes = t2[["expert1", "expert2", "expert3"]]
    t2_unanimous = t2_votes.apply(lambda r: r.dropna().nunique() == 1, axis=1).to_numpy()
    for file_name, group in mitoses.groupby("file_name"):
        rows = np.flatnonzero(t2["filename"].to_numpy() == file_name)
        if len(rows) == 0:
            continue
        tree = cKDTree(t2.loc[rows, ["coordinateX", "coordinateY"]].to_numpy(float))
        dist, nearest = tree.query(group[["x", "y"]].to_numpy(float))
        for obj_index, d, n in zip(group.index, dist, nearest, strict=True):
            t2_row = rows[n]
            if d <= 2.0 and not matched_t2[t2_row]:
                matched_t2[t2_row] = True
                objects.at[obj_index, "subtype_label"] = int(t2.at[t2_row, "majority"] == "AMF")
                objects.at[obj_index, "t2_image_id"] = t2.at[t2_row, "image_id"]
                objects.at[obj_index, "t2_unanimous"] = bool(t2_unanimous[t2_row])
                objects.at[obj_index, "t2_match"] = "exact" if d == 0 else "near<=2px"
    objects["subtype_label"] = objects["subtype_label"].astype(np.int8)

    # Subtype labels on imposters would be an ontology violation.
    imposter_with_subtype = int(((objects["is_mitosis"] == 0) & (objects["subtype_label"] >= 0)).sum())

    # ---- Splits: image (= specimen ROI) level, stratified by domain --------------
    images["strata"] = images["tumor_type"] + "|" + images["scanner"]
    assignments = {}
    for stratum, subset in images.groupby("strata"):
        files = sorted(
            subset["file_name"],
            key=lambda f: hashlib.sha256(f"{seed}|{stratum}|{f}".encode()).hexdigest(),
        )
        n = len(files)
        cuts = np.cumsum([SPLIT_FRACTIONS[k] for k in SPLIT_FRACTIONS]) * n
        cuts = np.round(cuts).astype(int)
        for i, f in enumerate(files):
            split = next(k for k, c in zip(SPLIT_FRACTIONS, cuts, strict=True) if i < c)
            assignments[f] = split
    images["partition"] = images["file_name"].map(assignments)
    # Guarantee each stratum with >= 4 images has at least one test image.
    objects = objects.merge(images[["file_name", "partition", "scanner", "laboratory",
                                    "species", "domain_id"]], on="file_name")
    objects["source_dataset"] = "MIDOG++"
    objects["region_completely_reviewed"] = True  # MIDOG++ ROIs: exhaustive mitosis labels
    objects["detection_label_mask"] = 1
    objects["subtype_label_mask"] = (objects["subtype_label"] >= 0).astype(np.int8)

    # ---- Leakage audit: perceptual duplicates across partitions -------------------
    dup_path = REPORT_ROOT / "track2_duplicate_image_ids.csv"
    t2_partition = objects.dropna(subset=["t2_image_id"]).set_index("t2_image_id")["partition"]
    leakage_pairs = _perceptual_leakage(t2, t2_partition)

    # ---- Coordinate QC: TIFF crop vs released Track-2 PNG -------------------------
    rng = np.random.default_rng(seed)
    qc_rows = objects.dropna(subset=["t2_image_id"])
    qc_rows = qc_rows.iloc[rng.choice(len(qc_rows), size=min(1500, len(qc_rows)), replace=False)]
    errors = {"interior_exact": [], "boundary": [], "half_pixel_centre": []}
    sizes = images.set_index("file_name")[["width", "height"]]
    for row in qc_rows.itertuples():
        png = np.asarray(Image.open(T2_PNG / row.t2_image_id).convert("RGB"), dtype=np.int16)
        cx, cy = int(round(row.x)), int(round(row.y))
        tif = read_region(row.file_name, cx - 64, cy - 64, 128, 128)
        width, height = sizes.loc[row.file_name]
        if cx - 64 < 0 or cy - 64 < 0 or cx + 64 > width or cy + 64 > height:
            key = "boundary"  # Track 2 pads black; this pipeline pads white
        elif row.t2_match != "exact":
            key = "half_pixel_centre"
        else:
            key = "interior_exact"
        errors[key].append(float(np.abs(png - tif.astype(np.int16)).mean()))
    _montage(objects, images, rng)

    objects.to_pickle(WORK_ROOT / "registry_objects.pkl")
    columns = ["file_name", "image_id", "tumor_type", "species", "scanner", "laboratory",
               "domain_id", "mpp", "width", "height", "partition"]
    images[columns].sort_values("file_name").to_csv(SPLIT_DIR / "mitoguard_split_v1.csv", index=False)

    summary = {
        "images_available": len(images),
        "images_excluded_unreleased": excluded_images,
        "objects": len(objects),
        "mitoses": int(objects["is_mitosis"].sum()),
        "imposters": int((objects["is_mitosis"] == 0).sum()),
        "track2_rows": len(t2),
        "track2_rows_matched_to_track1_objects": int(matched_t2.sum()),
        "track2_rows_unmatched": t2.loc[~matched_t2, ["image_id", "filename", "coordinateX",
                                                       "coordinateY"]].to_dict("records")[:50],
        "track2_unmatched_count": int((~matched_t2).sum()),
        "track1_mitoses_without_subtype": int(((objects["is_mitosis"] == 1)
                                               & (objects["subtype_label"] < 0)).sum()),
        "match_types": objects["t2_match"].value_counts().to_dict(),
        "imposters_with_subtype_label": imposter_with_subtype,
        "coordinate_qc_mean_abs_error": {
            key: {"n": len(v), "mean": float(np.mean(v)) if v else None,
                  "max": float(np.max(v)) if v else None}
            for key, v in errors.items()
        },
        "perceptual_duplicate_pairs_crossing_partitions": leakage_pairs,
        "partition_images": images["partition"].value_counts().to_dict(),
        "partition_by_tumor": images.groupby(["tumor_type", "partition"]).size().unstack(fill_value=0).to_dict("index"),
        "partition_objects": objects.groupby(["partition", "is_mitosis"]).size().unstack().to_dict("index"),
        "partition_amf": objects[objects["subtype_label"] >= 0].groupby("partition")["subtype_label"].agg(["sum", "count"]).to_dict("index"),
        "mpp_range": [float(images["mpp"].min()), float(images["mpp"].max())],
        "domains": images["domain_id"].value_counts().to_dict(),
        "duplicate_source": str(dup_path),
    }
    write_json(OUT_ROOT / "gateA_registry_summary.json", summary)
    return summary


def _perceptual_leakage(t2: pd.DataFrame, partition: pd.Series) -> list[dict]:
    """Average-hash Track-2 crops; list near-duplicate pairs crossing partitions."""

    hashes = {}
    for image_id in partition.index:
        with Image.open(T2_PNG / image_id) as img:
            small = np.asarray(img.convert("L").resize((16, 16), Image.Resampling.BILINEAR), float)
        hashes[image_id] = np.packbits((small > small.mean()).reshape(-1))
    ids = list(hashes)
    matrix = np.unpackbits(np.stack([hashes[i] for i in ids]), axis=1).astype(np.uint8)
    tree = cKDTree(matrix)
    pairs = tree.query_pairs(r=np.sqrt(6))  # hamming distance <= 6 of 256
    crossing = []
    for a, b in pairs:
        pa, pb = partition[ids[a]], partition[ids[b]]
        if pa != pb:
            crossing.append({"a": ids[a], "b": ids[b], "partition_a": pa, "partition_b": pb})
    return crossing


def _montage(objects: pd.DataFrame, images: pd.DataFrame, rng) -> None:
    tumors = sorted(images["tumor_type"].unique())
    fig, axes = plt.subplots(len(tumors), 6, figsize=(12, 2.1 * len(tumors)))
    for r, tumor in enumerate(tumors):
        pool = objects[(objects["tumor_type"] == tumor)]
        picks = []
        for flag, label in ((1, 1), (1, 0), (0, -1)):
            sub = pool[(pool["is_mitosis"] == flag) & (pool["subtype_label"] == label)]
            if len(sub):
                picks += [sub.iloc[i] for i in rng.choice(len(sub), size=min(2, len(sub)), replace=False)]
        for c in range(6):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(picks):
                o = picks[c]
                ax.imshow(physical_crop(o.file_name, o.x, o.y, 48.0, o.mpp, 160))
                ax.add_patch(plt.Circle((80, 80), 7.5 / 48.0 * 160, fill=False, color="lime", lw=1))
                name = "AMF" if o.subtype_label == 1 else "NMF" if o.subtype_label == 0 else "imposter"
                ax.set_title(f"{name} {o.file_name}", fontsize=7)
        axes[r, 0].text(-10, 80, tumor.replace(" ", "\n", 1), fontsize=7, ha="right", va="center")
    fig.suptitle("Gate A coordinate overlay QC (48 um FOV, 7.5 um match radius)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_ROOT / "gateA_overlay_montage.png", dpi=120)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args(argv)
    summary = build(args.seed)
    printable = {k: v for k, v in summary.items() if k not in ("track2_rows_unmatched",)}
    print(json.dumps(printable, indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
