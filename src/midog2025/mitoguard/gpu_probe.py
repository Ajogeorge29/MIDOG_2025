"""A10 at GPU scale: frozen-encoder linear probes on annotated MIDOG++ objects.

For every encoder, 224 px local crops (32 um field of view) of all 26,286 annotated objects
are embedded once ([CLS ; mean patch token]); standardised logistic-regression probes are
fitted on the train partition. Two oracle tasks are scored:

* verification: annotated mitosis vs expert-labelled imposter (AUROC, AP);
* subtype: atypical vs normal on annotated mitoses (AUROC, AP, balanced accuracy at the
  validation-optimal threshold).

The encoder for LoRA adaptation is chosen on the validation partition only; test numbers
are reported for the A10 table.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .common import OUT_ROOT, load_registry, write_json
from .evaluate import best_ba_threshold, oracle_subtype
from .features import CROP_PX, extract, feature_path

DEFAULT = "dinov3_vits16,lunit_vits16,dinov3_vitl16,phikon_v2,dinov3_vith16plus,midnight"


def annotation_features(backbone: str, workers: int, batch: int) -> tuple[np.ndarray, object]:
    objects, images = load_registry()
    cand = objects.copy()
    cand["cand_id"] = cand["object_id"]
    cand = cand.merge(images[["file_name", "mpp"]], on="file_name", suffixes=("_o", ""))
    path = feature_path(backbone, "local", "annotation")
    if path.exists():
        feats = np.load(path)
        ids = np.load(path.with_suffix(".ids.npy"))
        order = {k: i for i, k in enumerate(ids)}
        return feats[[order[k] for k in cand["cand_id"]]].astype(np.float32), cand
    started = time.perf_counter()
    feats = extract(cand, backbone, "local", workers, batch)
    np.save(path, feats)
    np.save(path.with_suffix(".ids.npy"), cand["cand_id"].to_numpy())
    print(f"{backbone}: embedded {len(cand)} crops in {(time.perf_counter() - started) / 60:.1f} min",
          flush=True)
    return feats.astype(np.float32), cand


def probe(x_tr, y_tr, x_ev: dict, c_grid=(0.01, 0.1, 1.0)) -> dict:
    scaler = StandardScaler().fit(x_tr)
    x_tr = scaler.transform(x_tr)
    best = None
    for c in c_grid:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=3000)
        clf.fit(x_tr, y_tr)
        s_val = clf.decision_function(scaler.transform(x_ev["validation"][0]))
        auc = roc_auc_score(x_ev["validation"][1], s_val)
        if best is None or auc > best[0]:
            best = (auc, c, clf)
    _, c, clf = best
    out = {"C": c}
    for part, (x, y) in x_ev.items():
        s = clf.decision_function(scaler.transform(x))
        out[part] = {"auroc": float(roc_auc_score(y, s)), "ap": float(average_precision_score(y, s)),
                     "scores": s}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", default=DEFAULT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args(argv)
    out_path = OUT_ROOT / "experiments" / "gpu_backbone_probe.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for backbone in args.backbones.split(","):
        if backbone in results:
            continue
        feats, cand = annotation_features(backbone, args.workers, args.batch)
        part = cand["partition"].to_numpy()
        is_mit = cand["is_mitosis"].to_numpy() == 1
        sub = cand["subtype_label"].to_numpy()
        res = {"crop_px": CROP_PX, "embedding_dim": int(feats.shape[1])}
        tr = part == "train"
        ver = probe(feats[tr], is_mit[tr].astype(int),
                    {p: (feats[part == p], is_mit[part == p].astype(int)) for p in ("validation", "test")})
        res["verification"] = {k: ({kk: vv for kk, vv in v.items() if kk != "scores"} if isinstance(v, dict) else v)
                               for k, v in ver.items()}
        m_tr = tr & is_mit & (sub >= 0)
        evs = {p: (feats[(part == p) & is_mit & (sub >= 0)], sub[(part == p) & is_mit & (sub >= 0)])
               for p in ("validation", "test")}
        st = probe(feats[m_tr], sub[m_tr], evs)
        tau = best_ba_threshold(evs["validation"][1], 1 / (1 + np.exp(-st["validation"]["scores"])))
        res["subtype"] = {"C": st["C"]}
        for p in ("validation", "test"):
            o = oracle_subtype(evs[p][1], 1 / (1 + np.exp(-st[p]["scores"])), tau)
            res["subtype"][p] = {"auroc": st[p]["auroc"], "ap": st[p]["ap"],
                                 "balanced_accuracy": o["balanced_accuracy"],
                                 "sensitivity": o["sensitivity"], "specificity": o["specificity"]}
        res["validation_composite"] = (res["verification"]["validation"]["auroc"]
                                       + res["subtype"]["validation"]["auroc"])
        results[backbone] = res
        write_json(out_path, results)
        print(f"{backbone:18s} dim {feats.shape[1]:5d} | ver AUROC val {res['verification']['validation']['auroc']:.4f} "
              f"test {res['verification']['test']['auroc']:.4f} | sub AUROC val {res['subtype']['validation']['auroc']:.4f} "
              f"test {res['subtype']['test']['auroc']:.4f} BA test {res['subtype']['test']['balanced_accuracy']:.4f}",
              flush=True)
    ranked = sorted((k for k in results if not k.startswith("_")),
                    key=lambda k: -results[k]["validation_composite"])
    results["_selection"] = {"rule": "max validation (verification AUROC + subtype AUROC)",
                             "ranking": ranked}
    write_json(out_path, results)
    print("ranking by validation composite:", ranked, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
