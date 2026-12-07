"""Candidate table construction and frozen-encoder embeddings.

Candidates
----------
* ``annotation``: every MIDOG++ object (mitoses and expert-labelled imposters)
  at its reference centre. Used for training and for oracle subtype metrics.
* ``proposal``: detector maxima at or above a recall-oriented floor. Training
  proposals that match no mitosis become mined negatives (MIDOG++ ROIs are
  exhaustively annotated for mitoses, so unmatched proposals inside them are
  valid negatives). Evaluation proposals form the end-to-end pipeline input.

Each candidate receives a 32 um local crop and a 96 um context crop (both
128 px). Embeddings are [CLS ; mean patch token] from a frozen encoder.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .common import (
    CONTEXT_FOV_UM,
    LOCAL_FOV_UM,
    MATCH_RADIUS_UM,
    WORK_ROOT,
    load_registry,
    match_points,
    physical_crop,
    write_json,
)
from .detector import stain_jitter

# The laptop run used 128 px crops; the GPU run sets MITOGUARD_CROP_PX=224 (the native
# pre-training resolution of the large encoders).
CROP_PX = int(os.getenv("MITOGUARD_CROP_PX", "128"))
BACKBONES = {
    "dinov3_vits16": "vit_small_patch16_dinov3.lvd1689m",
    "lunit_vits16": "hf-hub:1aurent/vit_small_patch16_224.lunit_dino",
    # GPU-scale encoders (natural-image DINOv3 and pathology foundation models).
    "dinov3_vitl16": "vit_large_patch16_dinov3.lvd1689m",
    "dinov3_vith16plus": "vit_huge_plus_patch16_dinov3.lvd1689m",
    "phikon_v2": "hf-transformers:owkin/phikon-v2",
    "midnight": "hf-transformers:kaiko-ai/midnight",
}
# Input normalisation published with each Hugging Face checkpoint.
HF_NORMALISATION = {
    "owkin/phikon-v2": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "kaiko-ai/midnight": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}


class HFDinov2Encoder(nn.Module):
    """Expose a transformers Dinov2Model with the timm ``forward_features`` contract."""

    def __init__(self, repo: str) -> None:
        super().__init__()
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(repo)
        self.num_prefix_tokens = 1 + int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.embed_dim = int(self.model.config.hidden_size)
        mean, std = HF_NORMALISATION[repo]
        self.pretrained_cfg = {"mean": mean, "std": std}

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=x).last_hidden_state

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - parity helper
        return self.forward_features(x)
FEATURE_DIR = WORK_ROOT / "features"
FEATURE_DIR.mkdir(parents=True, exist_ok=True)


META_COLS = ["file_name", "tumor_type", "species", "scanner", "laboratory", "domain_id", "mpp",
             "partition"]


def annotation_candidates(objects: pd.DataFrame) -> pd.DataFrame:
    ann = objects[["object_id", "file_name", "x", "y", "is_mitosis", "subtype_label"]].copy()
    ann["source"] = "annotation"
    ann["gt_object_id"] = ann["object_id"]
    ann["gt_kind"] = np.where(ann["is_mitosis"] == 1, "mitosis", "imposter")
    ann["det_score"] = np.nan
    return ann


def annotation_only_candidates() -> pd.DataFrame:
    objects, images = load_registry()
    cand = annotation_candidates(objects).join(images[META_COLS].set_index("file_name"), on="file_name")
    cand["det_score"] = 0.0
    cand["cand_id"] = np.arange(len(cand))
    return cand


def build_candidates(proposal_floor: float) -> pd.DataFrame:
    objects, images = load_registry()
    meta = images[META_COLS].set_index("file_name")
    ann = annotation_candidates(objects)

    proposals = pd.read_pickle(WORK_ROOT / "proposals.pkl")
    proposals = proposals[proposals["score"] >= proposal_floor].reset_index(drop=True)
    rows = []
    for f, group in proposals.groupby("file_name"):
        radius = MATCH_RADIUS_UM / float(meta.loc[f, "mpp"])
        objs = objects[objects["file_name"] == f]
        mit = objs[objs["is_mitosis"] == 1]
        imp = objs[objs["is_mitosis"] == 0]
        pxy, ps = group[["x", "y"]].to_numpy(), group["score"].to_numpy()
        pm, gm = match_points(pxy, ps, mit[["x", "y"]].to_numpy(), radius)
        im, _ = match_points(pxy, ps, imp[["x", "y"]].to_numpy(), radius)
        # Annotation candidates inherit the score of their matched proposal.
        for g_idx, p_idx in enumerate(gm):
            if p_idx >= 0:
                ann.loc[ann["object_id"] == mit.iloc[g_idx]["object_id"], "det_score"] = ps[p_idx]
        for k, (x, y, s) in enumerate(zip(pxy[:, 0], pxy[:, 1], ps, strict=True)):
            if pm[k] >= 0:
                o = mit.iloc[pm[k]]
                rows.append((f, x, y, s, 1, int(o["subtype_label"]), int(o["object_id"]), "mitosis"))
            elif im[k] >= 0:
                o = imp.iloc[im[k]]
                rows.append((f, x, y, s, 0, -1, int(o["object_id"]), "imposter"))
            else:
                rows.append((f, x, y, s, 0, -1, -1, "unmatched"))
    prop = pd.DataFrame(rows, columns=["file_name", "x", "y", "det_score", "is_mitosis",
                                       "subtype_label", "gt_object_id", "gt_kind"])
    prop["source"] = "proposal"
    prop["object_id"] = -1
    # Training negative pool (compute bound): a uniform random sample for ordinary /
    # context-stratified mining plus the top-scoring negatives for hard mining.
    prop = prop.join(meta[["partition"]], on="file_name")
    neg = np.flatnonzero(((prop["partition"] == "train") & (prop["gt_kind"] != "mitosis")).to_numpy())
    rng = np.random.default_rng(2025)
    uniform = set(rng.choice(neg, size=min(20000, len(neg)), replace=False).tolist())
    top = set(neg[np.argsort(-prop.loc[neg, "det_score"].to_numpy(), kind="stable")[:9000]].tolist())
    prop["train_pool"] = [("both" if (i in uniform and i in top) else "uniform" if i in uniform
                           else "top" if i in top else "") for i in range(len(prop))]
    prop = prop.drop(columns="partition")
    ann["det_score"] = ann["det_score"].fillna(0.0)
    ann["train_pool"] = ""
    cand = pd.concat([ann, prop], ignore_index=True)
    cand = cand.join(meta, on="file_name")
    cand["cand_id"] = np.arange(len(cand))
    cand.to_pickle(WORK_ROOT / "candidates.pkl")
    summary = {
        "proposal_floor": proposal_floor,
        "counts": cand.groupby(["partition", "source", "gt_kind"]).size().reset_index()
        .rename(columns={0: "n"}).to_dict("records"),
    }
    write_json(WORK_ROOT / "candidates_summary.json", summary)
    return cand


class CropDataset(Dataset):
    def __init__(self, cand: pd.DataFrame, fov_um: float, mean, std, augment_seed: int | None):
        self.rows = cand[["file_name", "x", "y", "mpp", "cand_id"]].to_numpy()
        self.fov = fov_um
        self.mean = np.asarray(mean, np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, np.float32).reshape(3, 1, 1)
        self.augment_seed = augment_seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        f, x, y, mpp, cid = self.rows[i]
        crop = physical_crop(f, x, y, self.fov, float(mpp), CROP_PX).astype(np.float32) / 255.0
        if self.augment_seed is not None:
            rng = np.random.default_rng(self.augment_seed * 7919 + int(cid))
            crop = np.rot90(crop, int(rng.integers(4)))
            if rng.random() < 0.5:
                crop = crop[:, ::-1]
            crop = stain_jitter(np.ascontiguousarray(crop), rng, strength=0.08)
        chw = (np.ascontiguousarray(crop).transpose(2, 0, 1) - self.mean) / self.std
        return torch.from_numpy(chw.astype(np.float32))


def load_encoder(backbone: str):
    import timm

    name = BACKBONES[backbone]
    if name.startswith("hf-transformers:"):
        model = HFDinov2Encoder(name.split(":", 1)[1]).eval()
    else:
        kwargs = {} if "dinov3" in name else {"img_size": CROP_PX}
        model = timm.create_model(name, pretrained=True, num_classes=0, **kwargs).eval()
    cfg = model.pretrained_cfg
    return model, cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))


def embed_tokens(model, x: torch.Tensor) -> torch.Tensor:
    tokens = model.forward_features(x)
    prefix = getattr(model, "num_prefix_tokens", 1)
    return torch.cat([tokens[:, 0], tokens[:, prefix:].mean(1)], dim=1)


@torch.inference_mode()
def extract(cand: pd.DataFrame, backbone: str, view: str, workers: int, batch: int) -> np.ndarray:
    model, mean, std = load_encoder(backbone)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    # bf16 weights on GPU: halves memory so large encoders can share the GPU with training.
    model = model.to(device, dtype=torch.bfloat16) if device.type == "cuda" else model
    fov = LOCAL_FOV_UM if view.startswith("local") else CONTEXT_FOV_UM
    augment_seed = 17 if view == "local_aug" else None
    ordered = cand.sort_values(["file_name", "cand_id"])
    loader = DataLoader(CropDataset(ordered, fov, mean, std, augment_seed), batch_size=batch,
                        num_workers=workers, persistent_workers=False, pin_memory=device.type == "cuda")
    out = []
    started = time.perf_counter()
    for i, x in enumerate(loader):
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z = embed_tokens(model, x)
        out.append(z.float().to(torch.float16).cpu().numpy())
        if i % 50 == 0:
            done = (i + 1) * batch
            print(f"{backbone}/{view}: {done}/{len(ordered)} "
                  f"{done / (time.perf_counter() - started):.1f} img/s", flush=True)
    features = np.concatenate(out)
    result = np.zeros((len(cand), features.shape[1]), dtype=np.float16)
    position = pd.Series(np.arange(len(cand)), index=cand["cand_id"].to_numpy())
    result[position.loc[ordered["cand_id"]].to_numpy()] = features
    return result


def feature_path(backbone: str, view: str, subset: str):
    return FEATURE_DIR / f"{backbone}__{view}__{subset}.npy"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-candidates", type=float, default=None,
                        help="proposal score floor; rebuilds candidates.pkl")
    parser.add_argument("--backbone", default="dinov3_vits16", choices=sorted(BACKBONES))
    parser.add_argument("--views", default="local,context")
    parser.add_argument("--subset", default="annotation", choices=["annotation", "proposal"])
    parser.add_argument("--partitions", default="train,validation,calibration,test")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.build_candidates is not None:
        build_candidates(args.build_candidates)
        if args.subset == "annotation" and args.views == "none":
            return 0
    if args.subset == "annotation":
        objects, images = load_registry()
        cand = objects.copy()
        cand["cand_id"] = cand["object_id"]
        cand = cand.merge(images[["file_name", "mpp"]], on="file_name", suffixes=("_o", ""))
    else:
        cand = pd.read_pickle(WORK_ROOT / "candidates.pkl")
        cand = cand[(cand["source"] == "proposal")
                    & ((cand["partition"] != "train") | (cand["gt_kind"] == "mitosis")
                       | (cand["train_pool"] != ""))]
    cand = cand[cand["partition"].isin(args.partitions.split(","))].reset_index(drop=True)
    for view in args.views.split(","):
        rows = cand if view != "local_aug" else cand[cand["partition"] == "train"]
        rows = rows.reset_index(drop=True)
        target = feature_path(args.backbone, view, args.subset)
        features = extract(rows, args.backbone, view, args.workers, args.batch)
        np.save(target, features)
        np.save(target.with_suffix(".ids.npy"), rows["cand_id"].to_numpy())
        print("saved", target, features.shape, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
