"""Spatial matching, end-to-end metrics, specimen bootstrap, calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import MATCH_RADIUS_UM, match_points


def f1_from_counts(tp, fp, fn):
    tp, fp, fn = (np.asarray(v, float) for v in (tp, fp, fn))
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    denom = precision + recall
    return np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)


class EndToEnd:
    """Per-image matching engine for a fixed set of evaluation proposals."""

    def __init__(self, proposals: pd.DataFrame, objects: pd.DataFrame, images: pd.DataFrame):
        self.images = images.reset_index(drop=True)
        self.files = self.images["file_name"].tolist()
        self.file_index = {f: i for i, f in enumerate(self.files)}
        self.area_mm2 = (self.images["width"] * self.images["height"]
                         * self.images["mpp"] ** 2 / 1e6).to_numpy()
        mpp = self.images.set_index("file_name")["mpp"]
        self.radius = {f: MATCH_RADIUS_UM / float(mpp[f]) for f in self.files}
        self.prop = proposals.reset_index(drop=True)
        self.prop_groups = {f: np.flatnonzero(self.prop["file_name"].to_numpy() == f)
                            for f in self.files}
        objs = objects[objects["file_name"].isin(self.files)]
        self.gt_mit = {f: g[["x", "y"]].to_numpy() for f, g in objs[objs["is_mitosis"] == 1].groupby("file_name")}
        self.gt_sub = {f: g["subtype_label"].to_numpy() for f, g in objs[objs["is_mitosis"] == 1].groupby("file_name")}
        self.gt_imp = {f: g[["x", "y"]].to_numpy() for f, g in objs[objs["is_mitosis"] == 0].groupby("file_name")}
        self.mimic_dense = {}
        from scipy.spatial import cKDTree

        for f in self.files:
            mit = self.gt_mit.get(f, np.zeros((0, 2)))
            imp = self.gt_imp.get(f, np.zeros((0, 2)))
            if len(mit) and len(imp):
                d, _ = cKDTree(imp).query(mit)
                self.mimic_dense[f] = d <= 50.0 / float(mpp[f])
            else:
                self.mimic_dense[f] = np.zeros(len(mit), bool)

    def counts(self, p_m: np.ndarray, p_a: np.ndarray, tau_m: float, tau_a: float,
               detection_only: bool = False) -> dict:
        """Per-image count arrays for detection, joint AMF, joint NMF."""

        n = len(self.files)
        keys = ["det_tp", "det_fp", "det_fn", "amf_tp", "amf_fp", "amf_fn", "nmf_tp", "nmf_fp",
                "nmf_fn", "fp_mimic", "fp_other", "mimic_dense_tp", "mimic_dense_n",
                "sub_conf_nn", "sub_conf_na", "sub_conf_an", "sub_conf_aa"]
        out = {k: np.zeros(n) for k in keys}
        for i, f in enumerate(self.files):
            idx = self.prop_groups[f]
            acc = idx[p_m[idx] >= tau_m]
            xy = self.prop.loc[acc, ["x", "y"]].to_numpy()
            score = p_m[acc]
            atyp = p_a[acc] >= tau_a
            gt = self.gt_mit.get(f, np.zeros((0, 2)))
            sub = self.gt_sub.get(f, np.zeros(0, int))
            r = self.radius[f]
            pm, gm = match_points(xy, score, gt, r)
            out["det_tp"][i] = (pm >= 0).sum()
            out["det_fp"][i] = (pm < 0).sum()
            out["det_fn"][i] = (gm < 0).sum()
            if detection_only:
                continue
            dense = self.mimic_dense[f]
            out["mimic_dense_n"][i] = dense.sum()
            out["mimic_dense_tp"][i] = ((gm >= 0) & dense).sum()
            unmatched = pm < 0
            if unmatched.any() and f in self.gt_imp:
                im, _ = match_points(xy[unmatched], score[unmatched], self.gt_imp[f], r)
                out["fp_mimic"][i] = (im >= 0).sum()
                out["fp_other"][i] = (im < 0).sum()
            else:
                out["fp_other"][i] = unmatched.sum()
            for j in np.flatnonzero(pm >= 0):
                truth = sub[pm[j]]
                if truth < 0:
                    continue
                key = f"sub_conf_{'a' if truth == 1 else 'n'}{'a' if atyp[j] else 'n'}"
                out[key][i] += 1
            # Joint AMF / NMF: match class-specific predictions to class-specific truth.
            for cls, flag in (("amf", atyp), ("nmf", ~atyp)):
                truth = gt[sub == (1 if cls == "amf" else 0)]
                cm, cg = match_points(xy[flag], (score * np.where(atyp, p_a[acc], 1 - p_a[acc]))[flag],
                                      truth, r)
                out[f"{cls}_tp"][i] = (cm >= 0).sum()
                out[f"{cls}_fp"][i] = (cm < 0).sum()
                out[f"{cls}_fn"][i] = (cg < 0).sum()
        return out

    def summarise(self, c: dict, sel: np.ndarray | None = None) -> dict:
        if sel is None:
            sel = np.arange(len(self.files))
        s = {k: float(v[sel].sum()) for k, v in c.items()}
        area = float(self.area_mm2[sel].sum())
        det_f1 = float(f1_from_counts(s["det_tp"], s["det_fp"], s["det_fn"]))
        amf_f1 = float(f1_from_counts(s["amf_tp"], s["amf_fp"], s["amf_fn"]))
        nmf_f1 = float(f1_from_counts(s["nmf_tp"], s["nmf_fp"], s["nmf_fn"]))
        sens = s["sub_conf_aa"] / max(1, s["sub_conf_aa"] + s["sub_conf_an"])
        spec = s["sub_conf_nn"] / max(1, s["sub_conf_nn"] + s["sub_conf_na"])
        return {
            "det_f1": det_f1,
            "det_precision": s["det_tp"] / max(1, s["det_tp"] + s["det_fp"]),
            "det_recall": s["det_tp"] / max(1, s["det_tp"] + s["det_fn"]),
            "amf_f1": amf_f1,
            "amf_precision": s["amf_tp"] / max(1, s["amf_tp"] + s["amf_fp"]),
            "amf_recall": s["amf_tp"] / max(1, s["amf_tp"] + s["amf_fn"]),
            "nmf_f1": nmf_f1,
            "fp_total": s["det_fp"], "fp_mimic": s["fp_mimic"], "fp_other": s["fp_other"],
            "fp_per_mm2": s["det_fp"] / max(area, 1e-9),
            "mimic_dense_recall": s["mimic_dense_tp"] / max(1, s["mimic_dense_n"]),
            "matched_subtype_balanced_accuracy": 0.5 * (sens + spec),
            "gt_mitoses": s["det_tp"] + s["det_fn"], "gt_amf": s["amf_tp"] + s["amf_fn"],
            "area_mm2": area,
        }


def choose_thresholds(engine: EndToEnd, p_m, p_a, recall_target: float | None = None) -> dict:
    grid_m = np.round(np.arange(0.05, 0.96, 0.025), 3)
    best_m, best_f1 = 0.5, -1
    sweep = []
    for t in grid_m:
        s = engine.summarise(engine.counts(p_m, p_a, t, 0.5, detection_only=True))
        sweep.append((t, s["det_f1"], s["det_recall"]))
        if s["det_f1"] > best_f1:
            best_m, best_f1 = float(t), s["det_f1"]
    result = {"tau_m": best_m}
    if recall_target is not None:
        ok = [t for t, _, r in sweep if r >= recall_target]
        result["tau_m_matched_recall"] = float(max(ok)) if ok else float(grid_m[0])
    best_a, best_af1 = 0.5, -1
    for t in np.round(np.arange(0.05, 0.96, 0.025), 3):
        s = engine.summarise(engine.counts(p_m, p_a, best_m, t))
        if s["amf_f1"] > best_af1:
            best_a, best_af1 = float(t), s["amf_f1"]
    result["tau_a"] = best_a
    return result


def oracle_subtype(y: np.ndarray, p: np.ndarray, tau: float) -> dict:
    pred = p >= tau
    sens = float((pred & (y == 1)).sum() / max(1, (y == 1).sum()))
    spec = float((~pred & (y == 0)).sum() / max(1, (y == 0).sum()))
    return {"balanced_accuracy": 0.5 * (sens + spec), "sensitivity": sens, "specificity": spec,
            "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
            "n": int(len(y)), "n_atypical": int((y == 1).sum())}


def best_ba_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))
    scores = [oracle_subtype(y, p, t)["balanced_accuracy"] for t in grid]
    return float(grid[int(np.argmax(scores))])


def ece(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    def nll(log_t):
        z = logits / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, z) - y * z))

    res = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def bootstrap_diff(stat_fn, n_images: int, n_boot: int = 2000, seed: int = 0) -> dict:
    """Specimen-level paired bootstrap; ``stat_fn(idx) -> difference``."""

    rng = np.random.default_rng(seed)
    point = stat_fn(np.arange(n_images))
    samples = np.array([stat_fn(rng.integers(0, n_images, n_images)) for _ in range(n_boot)])
    return {"estimate": float(point), "ci95": [float(np.quantile(samples, 0.025)),
                                               float(np.quantile(samples, 0.975))],
            "p_one_sided": float((samples <= 0).mean())}


def holm(pvalues: dict) -> dict:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for rank, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[k] = running
    return adjusted
