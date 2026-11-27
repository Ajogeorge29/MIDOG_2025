"""Gates B-F on cached frozen embeddings: ablations A0-A12, LOTO, calibration.

All thresholds are selected on the validation partition, temperatures on the
calibration partition, and every number reported for the test partition is
computed once per (variant, seed) after those choices are frozen.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import OUT_ROOT, WORK_ROOT, load_registry, seed_everything, write_json
from .evaluate import (
    EndToEnd,
    best_ba_threshold,
    bootstrap_diff,
    choose_thresholds,
    ece,
    f1_from_counts,
    fit_temperature,
    holm,
    oracle_subtype,
)
from .features import annotation_only_candidates, feature_path
from .heads import HeadConfig, MitoGuardHead, objective, per_sample_losses

SEEDS = (0, 1, 2)
RECALL_TARGET = 0.80

PREREGISTRATION = {
    "primary_family": {
        "A2_joint_vs_cascade": "joint_hier_local vs cascade_local; test joint AMF F1",
        "A3_hier_vs_flat": "joint_hier_local vs flat3_local; test joint AMF F1",
        "A5_gate_vs_local": "ctx_gate vs joint_hier_local; test FP at matched val recall (lower is better)",
        "A6_dropout_vs_gate": "final context-dropout gate vs ctx_gate; test detection F1",
        "A12_matched_capacity": "joint_wide_local vs cascade_local; test joint AMF F1",
    },
    "multiplicity": "Holm over the five one-sided specimen-bootstrap p-values (2000 resamples)",
    "threshold_policy": "tau_det: val recall>=0.95; tau_m: val detection F1; tau_a: val joint AMF F1 "
                        "given tau_m; oracle BA threshold: val oracle BA; matched-recall tau_m: "
                        f"largest tau_m with val recall >= {RECALL_TARGET}",
    "final_model_rule": "hier + residual gate; context dropout in {0, 0.25, 0.5} chosen by validation "
                        "composite (verification AP + subtype AUROC); ordinary mining",
    "seeds": list(SEEDS),
    "targets_from_methodology": {"difficult_FP_reduction": ">=15% relative at matched recall",
                                 "heldout_subtype_BA_gain": ">=2 pp",
                                 "joint_AMF_F1_gain_vs_cascade": ">=3 pp"},
    "adverse_region_proxy": "MIDOG++ provides no necrosis/inflammation masks; difficult-region "
                            "analysis uses expert-labelled imposters (mimic FPs) and mitoses with an "
                            "imposter within 50 um (mimic-dense recall).",
}


# --------------------------------------------------------------------------- data
class Bank:
    def __init__(self, backbone: str = "dinov3_vits16", proposals: bool = True,
                 standardize: bool = True):
        self.backbone = backbone
        if proposals:
            cand = pd.read_pickle(WORK_ROOT / "candidates.pkl")
        else:
            cand = annotation_only_candidates()
        self.cand = cand.reset_index(drop=True)
        self.objects, self.images = load_registry()
        n = len(self.cand)
        views = {}
        for view in ("local", "context", "local_aug"):
            arr = None
            for subset, key in (("annotation", "object_id"), ("proposal", "cand_id")):
                path = feature_path(backbone, view, subset)
                if not path.exists():
                    continue
                feats = np.load(path)
                ids = np.load(path.with_suffix(".ids.npy"))
                pos = pd.Series(np.arange(len(ids)), index=ids)
                rows = np.flatnonzero((self.cand["source"] == subset).to_numpy())
                keys = self.cand.loc[rows, key].to_numpy()
                present = np.isin(keys, ids)
                if arr is None:
                    arr = np.zeros((n, feats.shape[1]), np.float32)
                    has = np.zeros(n, bool)
                arr[rows[present]] = feats[pos.loc[keys[present]].to_numpy()].astype(np.float32)
                has[rows[present]] = True
            if arr is not None:
                views[view] = (arr, has)
        if standardize:
            # Per-feature z-scoring with statistics from training-partition annotations only.
            ref = ((self.cand["partition"] == "train") & (self.cand["source"] == "annotation")).to_numpy()
            for view in list(views):
                stats_view = "local" if view == "local_aug" else view
                arr_ref = views[stats_view][0][ref & views[stats_view][1]]
                mu, sd = arr_ref.mean(0), arr_ref.std(0) + 1e-6
                if view == "local_aug":
                    continue
                views[view] = ((views[view][0] - mu) / sd, views[view][1])
                if view == "local" and "local_aug" in views:
                    views["local_aug"] = ((views["local_aug"][0] - mu) / sd, views["local_aug"][1])
        self.local = torch.from_numpy(views["local"][0])
        self.has_local = views["local"][1]
        self.context = torch.from_numpy(views["context"][0]) if "context" in views else None
        self.local_aug = None
        if "local_aug" in views:
            aug, has = views["local_aug"]
            aug[~has] = views["local"][0][~has]
            self.local_aug = torch.from_numpy(aug)
            self.has_aug = torch.from_numpy(has)
        c = self.cand
        self.y_m = torch.tensor(c["is_mitosis"].to_numpy(), dtype=torch.float32)
        self.y_a = torch.tensor(c["subtype_label"].clip(lower=0).to_numpy(), dtype=torch.float32)
        self.m_a = torch.tensor(((c["subtype_label"] >= 0) & (c["is_mitosis"] == 1)).to_numpy(),
                                dtype=torch.float32)
        tumors = sorted(c["tumor_type"].unique())
        self.tumors = tumors
        self.group = torch.tensor(c["tumor_type"].map({t: i for i, t in enumerate(tumors)}).to_numpy())
        self.score = torch.from_numpy(self._score_logits())
        det_path = OUT_ROOT / "gateB_detector_metrics.json"
        self.tau_det = (float(json.loads(det_path.read_text())["proposal_threshold"])
                        if proposals and det_path.exists() else 0.0)

    def _score_logits(self) -> np.ndarray:
        """Detector logit per candidate; annotations take the max proposal within 7.5 um."""

        from scipy.spatial import cKDTree

        from .common import MATCH_RADIUS_UM

        c = self.cand
        score = c["det_score"].to_numpy(dtype=np.float64).copy()
        props = pd.read_pickle(WORK_ROOT / "proposals.pkl")
        ann = np.flatnonzero((c["source"] == "annotation").to_numpy())
        score[ann] = 0.02  # below the 0.03 inference floor
        by_file = {f: g for f, g in props.groupby("file_name")}
        for f, rows in pd.Series(ann).groupby(c.loc[ann, "file_name"].to_numpy()):
            if f not in by_file:
                continue
            g = by_file[f]
            tree = cKDTree(g[["x", "y"]].to_numpy())
            radius = MATCH_RADIUS_UM / float(c.loc[rows.iloc[0], "mpp"])
            hits = tree.query_ball_point(c.loc[rows.to_numpy(), ["x", "y"]].to_numpy(), r=radius)
            gs = g["score"].to_numpy()
            for r_idx, h in zip(rows.to_numpy(), hits, strict=True):
                if h:
                    score[r_idx] = gs[h].max()
        p = np.clip(score, 0.01, 0.99)
        return np.log(p / (1 - p)).astype(np.float32)

    def rows(self, partition=None, source=None, extra=None) -> np.ndarray:
        m = np.ones(len(self.cand), bool)
        if partition is not None:
            parts = [partition] if isinstance(partition, str) else partition
            m &= self.cand["partition"].isin(parts).to_numpy()
        if source is not None:
            m &= (self.cand["source"] == source).to_numpy()
        if extra is not None:
            m &= extra
        m &= self.has_local
        return np.flatnonzero(m)

    def eval_proposals(self, partition: str) -> np.ndarray:
        return self.rows(partition, "proposal", (self.cand["det_score"] >= self.tau_det).to_numpy())

    def train_rows(self, mining: str = "ordinary", seed: int = 0) -> np.ndarray:
        c = self.cand
        base = self.rows("train", extra=((c["source"] == "annotation")
                                         | (c["gt_kind"] == "mitosis")).to_numpy())
        base = base[(c.loc[base, "source"] == "annotation").to_numpy()
                    | (c.loc[base, "det_score"] >= self.tau_det).to_numpy()]
        if mining == "none":
            return base
        pool = self.rows("train", "proposal", ((c["gt_kind"] != "mitosis")
                                               & (c["det_score"] >= self.tau_det)).to_numpy())
        budget = min(len(pool), int(((c["source"] == "annotation") & (c["partition"] == "train")
                                     & (c["is_mitosis"] == 0)).sum()))
        rng = np.random.default_rng(1000 + seed)
        uniform_pool = pool[c.loc[pool, "train_pool"].isin(["uniform", "both"]).to_numpy()]
        if mining == "ordinary":
            mined = rng.choice(uniform_pool, size=budget, replace=False)
        elif mining == "hard":
            mined = pool[np.argsort(-c.loc[pool, "det_score"].to_numpy(), kind="stable")[:budget]]
        elif mining == "stratified":
            from sklearn.cluster import MiniBatchKMeans

            pool = uniform_pool
            km = MiniBatchKMeans(16, random_state=seed, n_init=3).fit(self.context[pool].numpy())
            labels = km.labels_
            per = int(math.ceil(budget / 16))
            picks = []
            for k in range(16):
                members = pool[labels == k]
                picks.append(rng.choice(members, size=min(per, len(members)), replace=False))
            mined = np.concatenate(picks)
            if len(mined) < budget:
                rest = np.setdiff1d(pool, mined)
                mined = np.concatenate([mined, rng.choice(rest, budget - len(mined), replace=False)])
            mined = mined[:budget]
        else:
            raise ValueError(mining)
        return np.concatenate([base, mined])


# ---------------------------------------------------------------------- training
def predict(model: MitoGuardHead, bank: Bank, idx: np.ndarray, context_override=None):
    model.eval()
    out_m, out_a = [], []
    with torch.no_grad():
        for s in range(0, len(idx), 4096):
            b = idx[s : s + 4096]
            ctx = bank.context[b] if context_override is None else context_override[s : s + 4096]
            o = model(bank.local[b], ctx, score=bank.score[b])
            out_m.append(o["logit_m"].numpy())
            out_a.append(o["logit_a"].numpy())
    return np.concatenate(out_m), np.concatenate(out_a)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def val_score(model, bank: Bank, kind: str) -> float:
    score = 0.0
    if kind in ("joint", "verify"):
        idx = bank.eval_proposals("validation")
        lm, _ = predict(model, bank, idx)
        score += average_precision_score(bank.y_m[idx].numpy(), lm)
    if kind in ("joint", "subtype"):
        idx = bank.rows("validation", "annotation", (bank.cand["is_mitosis"] == 1).to_numpy())
        _, la = predict(model, bank, idx)
        score += roc_auc_score(bank.y_a[idx].numpy(), la)
    return float(score)


def train_head(bank: Bank, cfg: HeadConfig, train_idx: np.ndarray, seed: int, kind: str = "joint",
               epochs: int = 20, lr: float = 5e-4, wd: float = 0.2, batch: int = 512,
               sampling: str = "uniform", dro: bool = False, stain_aug: bool = False,
               subtype_keep: np.ndarray | None = None, val_fn=None) -> tuple[MitoGuardHead, dict]:
    seed_everything(seed)
    torch.manual_seed(seed)
    cfg = copy.deepcopy(cfg)
    cfg.in_dim = bank.local.shape[1]
    model = MitoGuardHead(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    m_a_all = bank.m_a.clone()
    if subtype_keep is not None:  # simulated sparse subtype labels
        m_a_all = m_a_all * torch.from_numpy(subtype_keep.astype(np.float32))
    ma = m_a_all[train_idx]
    ya = bank.y_a[train_idx]
    pos_weight_a = float(((ma > 0) & (ya < 0.5)).sum() / max(1, ((ma > 0) & (ya > 0.5)).sum()))
    groups = bank.group[train_idx]
    n_groups = len(bank.tumors)
    if sampling == "balanced":
        counts = torch.bincount(groups, minlength=n_groups).float()
        weights = (1.0 / counts.clamp(min=1))[groups]
    q = torch.ones(n_groups) / n_groups
    bank_z = torch.zeros(0, 64)
    bank_y = torch.zeros(0, dtype=torch.long)
    steps_per_epoch = max(1, len(train_idx) // batch)
    total = epochs * steps_per_epoch
    step = 0
    best, best_state, history = -1e9, None, []
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        if sampling == "balanced":
            order = torch.multinomial(weights, len(train_idx), replacement=True, generator=gen)
        else:
            order = torch.randperm(len(train_idx), generator=gen)
        for s in range(steps_per_epoch):
            lr_now = lr * 0.5 * (1 + math.cos(math.pi * step / total))
            for g in opt.param_groups:
                g["lr"] = lr_now
            step += 1
            pos = order[s * batch : (s + 1) * batch]
            b = torch.from_numpy(train_idx)[pos]
            x_l = bank.local[b]
            if stain_aug and bank.local_aug is not None:
                use = (torch.rand(len(b), generator=gen) < 0.5) & bank.has_aug[b]
                x_l = torch.where(use[:, None], bank.local_aug[b], x_l)
            x_c = bank.context[b] if bank.context is not None else None
            keep = None
            if cfg.context_dropout > 0:
                keep = (torch.rand(len(b), generator=gen) >= cfg.context_dropout).float()
            out = model(x_l, x_c, keep, detach_subtype=epoch < cfg.subtype_stopgrad_epochs,
                        score=bank.score[b])
            data = {"y_m": bank.y_m[b], "m_v": torch.ones(len(b)), "y_a": bank.y_a[b],
                    "m_a": m_a_all[b], "group": bank.group[b]}
            if kind == "subtype":
                data["m_v"] = torch.zeros(len(b))
            if cfg.supcon_weight > 0:
                data["bank_z"], data["bank_y"] = bank_z, bank_y
            if dro:
                losses = per_sample_losses(out, data, pos_weight_a)
                if kind == "subtype":
                    losses = losses * data["m_a"]
                g_loss = torch.zeros(n_groups).index_add(0, data["group"], losses)
                g_cnt = torch.zeros(n_groups).index_add(0, data["group"], torch.ones(len(b)))
                present = g_cnt > 0
                g_mean = torch.where(present, g_loss / g_cnt.clamp(min=1), torch.zeros_like(g_loss))
                q = q * torch.exp(0.01 * g_mean.detach() * present)
                q = q / q.sum()
                loss = (q * g_mean).sum()
            else:
                loss, _ = objective(out, data, cfg, pos_weight_a)
            if cfg.supcon_weight > 0:
                sel = (data["m_a"] > 0.5) & (data["y_m"] > 0.5)
                bank_z = torch.cat([bank_z, torch.nn.functional.normalize(out["proj"][sel], dim=1).detach()])[-2048:]
                bank_y = torch.cat([bank_y, data["y_a"][sel].long()])[-2048:]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        score = val_fn(model) if val_fn is not None else val_score(model, bank, kind)
        history.append(score)
        if score > best:
            best, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    n_params = sum(p.numel() for n, p in model.named_parameters()
                   if not n.startswith("project") or cfg.supcon_weight > 0)
    return model, {"val_history": history, "best_val": best, "pos_weight_a": pos_weight_a,
                   "params": n_params}


class Predictor:
    """Joint model or cascade pair exposing logits for candidate rows."""

    def __init__(self, verifier, subtyper=None):
        self.verifier, self.subtyper = verifier, subtyper

    def __call__(self, bank: Bank, idx: np.ndarray, context_override=None):
        lm, la = predict(self.verifier, bank, idx, context_override)
        if self.subtyper is not None:
            _, la = predict(self.subtyper, bank, idx, context_override)
        return lm, la

    @property
    def params(self) -> int:
        def count(m):
            return sum(p.numel() for n, p in m.named_parameters() if not n.startswith("project"))
        return count(self.verifier) + (count(self.subtyper) if self.subtyper else 0)


# -------------------------------------------------------------------- variants
BASE = HeadConfig(fusion="local", loss="hier")


def variant_specs() -> dict:
    v = {}
    v["cascade_local"] = {"cascade": True, "cfg": BASE}
    v["joint_hier_local"] = {"cfg": BASE}
    v["joint_hiernll_local"] = {"cfg": HeadConfig(fusion="local", loss="hier_nll")}
    v["flat3_local"] = {"cfg": HeadConfig(fusion="local", loss="flat3")}
    v["joint_stopgrad_local"] = {"cfg": HeadConfig(fusion="local", loss="hier", subtype_stopgrad_epochs=5)}
    v["joint_adapters_local"] = {"cfg": HeadConfig(fusion="local", loss="hier", adapters=True)}
    v["joint_wide_local"] = {"cfg": HeadConfig(fusion="local", loss="hier", width=448)}
    v["ctx_context_only"] = {"cfg": HeadConfig(fusion="context", loss="hier")}
    v["ctx_concat"] = {"cfg": HeadConfig(fusion="concat", loss="hier")}
    v["ctx_gate"] = {"cfg": HeadConfig(fusion="gate", loss="hier")}
    v["ctx_gate_drop25"] = {"cfg": HeadConfig(fusion="gate", loss="hier", context_dropout=0.25)}
    v["ctx_gate_drop50"] = {"cfg": HeadConfig(fusion="gate", loss="hier", context_dropout=0.5)}
    return v


def final_followups(final_cfg: HeadConfig) -> dict:
    v = {}
    v["cascade_final_context"] = {"cascade": True, "cfg": final_cfg}
    v["final_subtype_fused"] = {"cfg": _with(final_cfg, subtype_input="fused")}
    v["mining_none"] = {"cfg": final_cfg, "mining": "none"}
    v["mining_hard"] = {"cfg": final_cfg, "mining": "hard"}
    v["mining_stratified"] = {"cfg": final_cfg, "mining": "stratified"}
    v["final_focal"] = {"cfg": _with(final_cfg, focal_gamma=2.0)}
    v["final_supcon"] = {"cfg": _with(final_cfg, supcon_weight=0.2)}
    v["final_balanced"] = {"cfg": final_cfg, "sampling": "balanced"}
    v["final_groupdro"] = {"cfg": final_cfg, "dro": True}
    v["final_stainaug"] = {"cfg": final_cfg, "stain_aug": True}
    return v


def _with(cfg: HeadConfig, **kw) -> HeadConfig:
    c = copy.deepcopy(cfg)
    for k, val in kw.items():
        setattr(c, k, val)
    return c


def fit_variant(bank: Bank, spec: dict, seed: int, subtype_keep=None) -> tuple[Predictor, dict]:
    train_idx = bank.train_rows(spec.get("mining", "ordinary"), seed)
    kw = {"sampling": spec.get("sampling", "uniform"), "dro": spec.get("dro", False),
          "stain_aug": spec.get("stain_aug", False), "subtype_keep": subtype_keep}
    cfg = spec["cfg"]
    if spec.get("cascade"):
        ver, i1 = train_head(bank, _with(cfg, loss="verify_only"), train_idx, seed, kind="verify", **kw)
        keep = bank.m_a.numpy() > 0
        if subtype_keep is not None:
            keep &= subtype_keep
        sub_idx = train_idx[keep[train_idx]]
        sub, i2 = train_head(bank, _with(cfg, loss="subtype_only", fusion="local"), sub_idx, seed,
                             kind="subtype", **kw)
        return Predictor(ver, sub), {"verifier": i1, "subtyper": i2}
    model, info = train_head(bank, cfg, train_idx, seed, kind="joint", **kw)
    return Predictor(model), info


# ------------------------------------------------------------------ evaluation
class Evaluator:
    def __init__(self, bank: Bank):
        self.bank = bank
        objs, imgs = bank.objects, bank.images
        self.idx = {p: bank.eval_proposals(p) for p in ("validation", "calibration", "test")}
        self.engine = {p: EndToEnd(bank.cand.loc[self.idx[p]], objs, imgs[imgs["partition"] == p])
                       for p in ("validation", "test")}
        mit = (bank.cand["is_mitosis"] == 1).to_numpy()
        self.oracle_sub = {p: bank.rows(p, "annotation", mit) for p in ("validation", "test", "calibration")}
        self.oracle_ver = {p: bank.rows(p, "annotation") for p in ("validation", "test")}
        test_imgs = imgs[imgs["partition"] == "test"].reset_index(drop=True)
        self.test_tumor = test_imgs["tumor_type"].to_numpy()
        test_sub_files = bank.cand.loc[self.oracle_sub["test"], "file_name"].to_numpy()
        self.test_sub_img = pd.Series(range(len(test_imgs)), index=test_imgs["file_name"]).loc[test_sub_files].to_numpy()

    def run(self, predictor: Predictor) -> dict:
        b = self.bank
        lm_v, la_v = predictor(b, self.idx["validation"])
        th = choose_thresholds(self.engine["validation"], sigmoid(lm_v), sigmoid(la_v), RECALL_TARGET)
        lm_t, la_t = predictor(b, self.idx["test"])
        pm_t, pa_t = sigmoid(lm_t), sigmoid(la_t)
        eng = self.engine["test"]
        counts = eng.counts(pm_t, pa_t, th["tau_m"], th["tau_a"])
        counts_mr = eng.counts(pm_t, pa_t, th["tau_m_matched_recall"], th["tau_a"])
        res = {"thresholds": th, "test": eng.summarise(counts),
               "test_matched_recall": eng.summarise(counts_mr)}
        res["test_by_tumor"] = {t: eng.summarise(counts, np.flatnonzero(self.test_tumor == t))
                                for t in sorted(set(self.test_tumor))}
        # Oracle subtype (ground-truth mitosis crops)
        _, la_ov = predictor(b, self.oracle_sub["validation"])
        y_ov = b.y_a[self.oracle_sub["validation"]].numpy()
        tau_ba = best_ba_threshold(y_ov, sigmoid(la_ov))
        _, la_ot = predictor(b, self.oracle_sub["test"])
        y_ot = b.y_a[self.oracle_sub["test"]].numpy()
        res["oracle_subtype_test"] = oracle_subtype(y_ot, sigmoid(la_ot), tau_ba)
        res["oracle_subtype_test"]["threshold"] = tau_ba
        res["oracle_subtype_by_tumor"] = {}
        tumors_t = b.cand.loc[self.oracle_sub["test"], "tumor_type"].to_numpy()
        for t in sorted(set(tumors_t)):
            m = tumors_t == t
            res["oracle_subtype_by_tumor"][t] = oracle_subtype(y_ot[m], sigmoid(la_ot[m]), tau_ba)
        # Oracle verification (annotated mitoses vs expert imposters)
        lm_vt, _ = predictor(b, self.oracle_ver["test"])
        y_vt = b.y_m[self.oracle_ver["test"]].numpy()
        res["oracle_verification_test"] = {"auroc": float(roc_auc_score(y_vt, lm_vt)),
                                           "ap": float(average_precision_score(y_vt, lm_vt))}
        res["test_verification_ap_proposals"] = float(average_precision_score(b.y_m[self.idx["test"]].numpy(), lm_t))
        res["test_joint_amf_ap"] = float(average_precision_score(
            ((b.y_m[self.idx["test"]] > 0) & (b.y_a[self.idx["test"]] > 0)).numpy(), pm_t * pa_t))
        raw = {"counts": counts, "counts_mr": counts_mr,
               "oracle_y": y_ot, "oracle_pred": sigmoid(la_ot) >= tau_ba}
        return res, raw


def aggregate(per_seed: list[dict]) -> dict:
    def walk(items):
        first = items[0]
        if isinstance(first, dict):
            return {k: walk([it[k] for it in items]) for k in first if all(k in it for it in items)}
        if isinstance(first, (int, float)) and not isinstance(first, bool):
            vals = [float(v) for v in items if v is not None]
            return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        return first
    return walk(per_seed)


def amf_f1_stat(raw_list, idx):
    vals = [f1_from_counts(r["counts"]["amf_tp"][idx].sum(), r["counts"]["amf_fp"][idx].sum(),
                           r["counts"]["amf_fn"][idx].sum()) for r in raw_list]
    return float(np.mean(vals))


def det_f1_stat(raw_list, idx):
    vals = [f1_from_counts(r["counts"]["det_tp"][idx].sum(), r["counts"]["det_fp"][idx].sum(),
                           r["counts"]["det_fn"][idx].sum()) for r in raw_list]
    return float(np.mean(vals))


def fp_mr_stat(raw_list, idx):
    return float(np.mean([r["counts_mr"]["det_fp"][idx].sum() for r in raw_list]))


# ---------------------------------------------------------------- diagnostics
def context_swap(bank: Bank, predictor: Predictor, tau_m: float, seed: int = 0) -> dict:
    """Replace each test object's context with one from a different image."""

    rng = np.random.default_rng(seed)
    idx = bank.rows("test", "annotation")
    files = bank.cand.loc[idx, "file_name"].to_numpy()
    y = bank.y_m[idx].numpy()
    donors_neg = bank.rows("test", "proposal", (bank.cand["gt_kind"] == "unmatched").to_numpy())
    donors_pos = idx[y == 1]
    out = {}
    lm, _ = predictor(bank, idx)
    p0 = sigmoid(lm)
    for name, donors in (("background_context", donors_neg), ("mitosis_context", donors_pos)):
        pick = rng.choice(donors, size=len(idx))
        same = bank.cand.loc[pick, "file_name"].to_numpy() == files
        while same.any():
            pick[same] = rng.choice(donors, size=int(same.sum()))
            same = bank.cand.loc[pick, "file_name"].to_numpy() == files
        lm2, _ = predictor(bank, idx, context_override=bank.context[pick])
        p1 = sigmoid(lm2)
        out[name] = {
            "mitoses_mean_delta_pM": float((p1 - p0)[y == 1].mean()),
            "imposters_mean_delta_pM": float((p1 - p0)[y == 0].mean()),
            "mitoses_flipped_to_reject": float(((p0 >= tau_m) & (p1 < tau_m))[y == 1].mean()),
            "imposters_flipped_to_accept": float(((p0 < tau_m) & (p1 >= tau_m))[y == 0].mean()),
        }
    return out


def calibration_and_review(bank: Bank, ev: Evaluator, predictor: Predictor, th: dict) -> dict:
    idx_c, idx_t = ev.idx["calibration"], ev.idx["test"]
    lm_c, _ = predictor(bank, idx_c)
    t_m = fit_temperature(lm_c, bank.y_m[idx_c].numpy())
    sub_c = ev.oracle_sub["calibration"]
    _, la_c = predictor(bank, sub_c)
    t_a = fit_temperature(la_c, bank.y_a[sub_c].numpy())
    lm_t, la_t = predictor(bank, idx_t)
    y_m = bank.y_m[idx_t].numpy()
    _, la_ot = predictor(bank, ev.oracle_sub["test"])
    y_a = bank.y_a[ev.oracle_sub["test"]].numpy()
    res = {"temperature_m": t_m, "temperature_a": t_a}
    for tag, tm, ta in (("uncalibrated", 1.0, 1.0), ("temperature_scaled", t_m, t_a)):
        pm = sigmoid(lm_t / tm)
        pa = sigmoid(la_ot / ta)
        res[tag] = {"verification_ece": ece(y_m, pm), "verification_brier": float(np.mean((pm - y_m) ** 2)),
                    "subtype_ece": ece(y_a, pa), "subtype_brier": float(np.mean((pa - y_a) ** 2))}
        res[tag]["subtype_by_tumor_ece"] = {
            t: ece(y_a[m], pa[m]) for t in sorted(set(bank.cand.loc[ev.oracle_sub["test"], "tumor_type"]))
            for m in [(bank.cand.loc[ev.oracle_sub["test"], "tumor_type"] == t).to_numpy()]}
    # Selective review on calibrated probabilities. Tau re-expressed on the calibrated scale.
    tau_m = sigmoid(np.log(th["tau_m"] / (1 - th["tau_m"])) / t_m)
    tau_a = sigmoid(np.log(th["tau_a"] / (1 - th["tau_a"])) / t_a)
    pm = sigmoid(lm_t / t_m)
    pa = sigmoid(la_t / t_a)
    truth = np.where(y_m < 0.5, 0, 1 + bank.y_a[idx_t].numpy()).astype(int)
    has_sub = (bank.m_a[idx_t].numpy() > 0) | (y_m < 0.5)
    pred = np.where(pm < tau_m, 0, np.where(pa >= tau_a, 2, 1))
    eng = ev.engine["test"]
    area = float(eng.area_mm2.sum())
    gt_amf = float(sum((v == 1).sum() for v in eng.gt_sub.values()))
    curve = []
    for delta in (0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3):
        review = (np.abs(pm - tau_m) < delta) | ((pm >= tau_m) & (np.abs(pa - tau_a) < delta))
        auto = ~review & has_sub
        err = float((pred[auto] != truth[auto]).mean()) if auto.any() else 0.0
        # AMF recall after abstention: unique GT AMF objects found by auto-accepted atypical calls.
        found = bank.cand.loc[idx_t[auto & (pred == 2) & (truth == 2)], "gt_object_id"].nunique()
        curve.append({"delta": delta, "coverage": float((~review).mean()),
                      "selective_risk_3class": err, "amf_recall_after_abstention": found / max(gt_amf, 1),
                      "review_referrals_per_mm2": float(review.sum() / area),
                      "referrals": int(review.sum())})
    res["risk_coverage"] = curve
    return res


# --------------------------------------------------------------------- LOTO
def loto(bank: Bank, setups: dict, seeds=SEEDS, epochs: int = 20) -> dict:
    """Leave-one-tumour-out oracle subtype generalisation (annotation mitoses)."""

    c = bank.cand
    ann_mit = ((c["source"] == "annotation") & (c["is_mitosis"] == 1)).to_numpy() & bank.has_local
    results = {}
    for name, spec in setups.items():
        folds = {}
        for tumor in bank.tumors:
            held = (c["tumor_type"] == tumor).to_numpy()
            tr = np.flatnonzero(ann_mit & ~held & (c["partition"] == "train").to_numpy())
            va = np.flatnonzero(ann_mit & ~held & (c["partition"] == "validation").to_numpy())
            te = np.flatnonzero(ann_mit & held)
            y_va, y_te = bank.y_a[va].numpy(), bank.y_a[te].numpy()

            def vfn(model, va=va, y_va=y_va):
                _, la = predict(model, bank, va)
                return float(roc_auc_score(y_va, la))

            seeds_out = []
            for seed in seeds:
                cfg = _with(spec.get("cfg", HeadConfig(fusion="local", loss="subtype_only")),
                            loss="subtype_only", fusion="local")
                model, _ = train_head(bank, cfg, tr, seed, kind="subtype", epochs=epochs,
                                      sampling=spec.get("sampling", "uniform"), dro=spec.get("dro", False),
                                      stain_aug=spec.get("stain_aug", False), val_fn=vfn)
                _, la_va = predict(model, bank, va)
                tau = best_ba_threshold(y_va, sigmoid(la_va))
                _, la_te = predict(model, bank, te)
                seeds_out.append(oracle_subtype(y_te, sigmoid(la_te), tau))
            folds[tumor] = aggregate(seeds_out)
        ba = [f["balanced_accuracy"]["mean"] for f in folds.values()]
        results[name] = {"folds": folds, "mean_ba": float(np.mean(ba)), "worst_ba": float(np.min(ba)),
                         "worst_tumor": list(folds)[int(np.argmin(ba))],
                         "mean_auroc": float(np.mean([f["auroc"]["mean"] for f in folds.values()]))}
        print(f"LOTO {name}: mean BA {results[name]['mean_ba']:.4f} worst {results[name]['worst_ba']:.4f}",
              flush=True)
    return results


# -------------------------------------------------------------------- driver
def run_variants(bank, ev, specs, results, raws, store_models=None):
    for name, spec in specs.items():
        if name in results:
            continue
        t0 = time.perf_counter()
        per_seed, raw_seed, infos = [], [], []
        for seed in SEEDS:
            predictor, info = fit_variant(bank, spec, seed)
            r, raw = ev.run(predictor)
            r["params"] = predictor.params
            per_seed.append(r)
            raw_seed.append(raw)
            infos.append(info)
            if store_models is not None and seed == 0:
                store_models[name] = predictor
        results[name] = aggregate(per_seed)
        results[name]["per_seed_test"] = [p["test"] for p in per_seed]
        results[name]["val_composite_seeds"] = [i.get("best_val") for i in infos]
        results[name]["train_info_seed0"] = {k: (v if not isinstance(v, dict) else
                                                 {kk: vv for kk, vv in v.items() if kk != "val_history"})
                                             for k, v in infos[0].items()} if isinstance(infos[0], dict) else {}
        raws[name] = raw_seed
        t = results[name]["test"]
        print(f"{name:28s} detF1 {t['det_f1']['mean']:.4f} amfF1 {t['amf_f1']['mean']:.4f}±{t['amf_f1']['sd']:.4f} "
              f"BA {results[name]['oracle_subtype_test']['balanced_accuracy']['mean']:.4f} "
              f"FP@R {results[name]['test_matched_recall']['fp_total']['mean']:.0f} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--stage", default="all",
                        choices=["all", "core", "followups", "sparsity", "annotation-only"])
    parser.add_argument("--backbone", default="dinov3_vits16",
                        help="frozen encoder whose cached embeddings feed the heads")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    out_dir = OUT_ROOT / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    prereg_path = out_dir / "preregistration.json"
    if not prereg_path.exists():
        body = dict(PREREGISTRATION, created_utc=datetime.now(timezone.utc).isoformat())
        body["sha256"] = hashlib.sha256(json.dumps(PREREGISTRATION, sort_keys=True).encode()).hexdigest()
        write_json(prereg_path, body)

    if args.stage == "annotation-only":
        # Oracle-level experiments that do not depend on detector proposals.
        side_path = out_dir / "loto_backbone_results.json"
        side = {}
        ann_bank = Bank("dinov3_vits16", proposals=False)
        side["_loto_dinov3"] = loto(ann_bank, LOTO_SETUPS)
        write_json(side_path, side)
        side["_a10_backbones"] = backbone_comparison()
        write_json(side_path, side)
        print("done", flush=True)
        return 0

    bank = Bank(args.backbone)
    ev = Evaluator(bank)
    results_path = out_dir / "ablation_results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    raws_path = WORK_ROOT / "ablation_raw.pkl"
    raws = pd.read_pickle(raws_path) if raws_path.exists() else {}
    models = {}

    if args.stage in ("all", "core"):
        run_variants(bank, ev, variant_specs(), results, raws, models)
        write_json(results_path, results)
        pd.to_pickle(raws, raws_path)

    # Final-model rule (validation only): best context dropout by val composite.
    drop_choice = {}
    for name, p in (("ctx_gate", 0.0), ("ctx_gate_drop25", 0.25), ("ctx_gate_drop50", 0.5)):
        drop_choice[p] = float(np.mean(results[name]["val_composite_seeds"]))
    final_p = max(drop_choice, key=drop_choice.get)
    final_cfg = HeadConfig(fusion="gate", loss="hier", context_dropout=final_p)
    final_name = {0.0: "ctx_gate", 0.25: "ctx_gate_drop25", 0.5: "ctx_gate_drop50"}[final_p]
    results["_final_model"] = {"name": final_name, "context_dropout": final_p,
                               "validation_composite": drop_choice}

    if args.stage in ("all", "followups"):
        run_variants(bank, ev, final_followups(final_cfg), results, raws, models)
        write_json(results_path, results)
        pd.to_pickle(raws, raws_path)

        # Primary hypothesis family: specimen-level paired bootstrap + Holm.
        n_img = len(ev.engine["test"].files)
        tests = {
            "A2_joint_vs_cascade": lambda i: amf_f1_stat(raws["joint_hier_local"], i) - amf_f1_stat(raws["cascade_local"], i),
            "A3_hier_vs_flat": lambda i: amf_f1_stat(raws["joint_hier_local"], i) - amf_f1_stat(raws["flat3_local"], i),
            "A5_gate_vs_local": lambda i: fp_mr_stat(raws["joint_hier_local"], i) - fp_mr_stat(raws["ctx_gate"], i),
            "A6_dropout_vs_gate": lambda i: det_f1_stat(raws[final_name], i) - det_f1_stat(raws["ctx_gate"], i),
            "A12_matched_capacity": lambda i: amf_f1_stat(raws["joint_wide_local"], i) - amf_f1_stat(raws["cascade_local"], i),
        }
        primary = {k: bootstrap_diff(fn, n_img) for k, fn in tests.items()}
        adj = holm({k: v["p_one_sided"] for k, v in primary.items()})
        for k in primary:
            primary[k]["p_holm"] = adj[k]
        secondary = {
            "final_vs_cascade_final_context_amfF1": bootstrap_diff(lambda i: amf_f1_stat(raws[final_name], i) - amf_f1_stat(raws["cascade_final_context"], i), n_img),
            "final_vs_cascade_local_amfF1": bootstrap_diff(lambda i: amf_f1_stat(raws[final_name], i) - amf_f1_stat(raws["cascade_local"], i), n_img),
            "final_vs_local_FP_at_matched_recall": bootstrap_diff(lambda i: fp_mr_stat(raws["joint_hier_local"], i) - fp_mr_stat(raws[final_name], i), n_img),
            "mining_stratified_vs_none_detF1": bootstrap_diff(lambda i: det_f1_stat(raws["mining_stratified"], i) - det_f1_stat(raws["mining_none"], i), n_img),
            "mining_ordinary_vs_none_detF1": bootstrap_diff(lambda i: det_f1_stat(raws[final_name], i) - det_f1_stat(raws["mining_none"], i), n_img),
        }
        results["_statistics"] = {"primary": primary, "secondary_unadjusted": secondary}

        # Diagnostics on seed-0 models
        if final_name not in models:
            models[final_name], _ = fit_variant(bank, {"cfg": final_cfg}, 0)
        diag = {}
        for name in ("ctx_concat", "ctx_gate", "ctx_gate_drop25", "ctx_gate_drop50"):
            pred = models.get(name) or fit_variant(bank, variant_specs()[name], 0)[0]
            tau = results[name]["thresholds"]["tau_m"]["mean"]
            diag[name] = context_swap(bank, pred, tau)
            if pred.verifier.cfg.fusion == "gate":
                idx = ev.idx["test"]
                with torch.no_grad():
                    o = pred.verifier(bank.local[idx], bank.context[idx], score=bank.score[idx])
                diag[name]["mean_gate"] = float(o["gate"].mean())
        results["_context_swap_diagnostic"] = diag
        th = {k: results[final_name]["thresholds"][k]["mean"] for k in ("tau_m", "tau_a")}
        results["_calibration_review"] = calibration_and_review(bank, ev, models[final_name], th)
        export_predictions(bank, ev, models[final_name], th, results["_calibration_review"])
        write_json(results_path, results)
        pd.to_pickle(raws, raws_path)

    if args.stage in ("all", "sparsity"):
        sparsity = {}
        rng = np.random.default_rng(7)
        u = rng.random(len(bank.cand))
        for frac in (1.0, 0.25, 0.1):
            keep = u < frac
            row = {}
            for name, spec in (("cascade_local", variant_specs()["cascade_local"]),
                               ("joint_hier_local", variant_specs()["joint_hier_local"]),
                               ("final", {"cfg": final_cfg})):
                per_seed = []
                for seed in SEEDS:
                    pred, _ = fit_variant(bank, spec, seed, subtype_keep=keep)
                    r, _ = ev.run(pred)
                    per_seed.append({"amf_f1": r["test"]["amf_f1"], "oracle_ba": r["oracle_subtype_test"]["balanced_accuracy"],
                                     "oracle_auroc": r["oracle_subtype_test"]["auroc"]})
                row[name] = aggregate(per_seed)
                print(f"sparsity {frac} {name}: {row[name]}", flush=True)
            sparsity[str(frac)] = row
        results["_label_sparsity"] = sparsity
        write_json(results_path, results)

    print("done", flush=True)
    return 0


LOTO_SETUPS = {
    "erm_wce": {},
    "focal": {"cfg": HeadConfig(fusion="local", loss="subtype_only", focal_gamma=2.0)},
    "supcon": {"cfg": HeadConfig(fusion="local", loss="subtype_only", supcon_weight=0.2)},
    "balanced_sampling": {"sampling": "balanced"},
    "group_dro": {"dro": True},
    "stain_aug": {"stain_aug": True},
}


def backbone_comparison() -> dict:
    """A10: equal-capacity ViT-S/16 encoders (DINOv3 natural-image vs Lunit DINO pathology)."""

    out = {}
    for backbone in ("dinov3_vits16", "lunit_vits16"):
        bank = Bank(backbone, proposals=False)
        bank.tau_det = 0.0
        c = bank.cand
        mit = (c["is_mitosis"] == 1).to_numpy()
        tr = bank.rows("train")
        res = {}
        for fusion in ("local", "gate"):
            seeds_ver, seeds_sub = [], []
            va_v, te_v = bank.rows("validation"), bank.rows("test")
            va_s, te_s = bank.rows("validation", extra=mit), bank.rows("test", extra=mit)

            def vfn(model, va_v=va_v, va_s=va_s, bank=bank):
                lm, _ = predict(model, bank, va_v)
                _, la = predict(model, bank, va_s)
                return float(average_precision_score(bank.y_m[va_v].numpy(), lm)
                             + roc_auc_score(bank.y_a[va_s].numpy(), la))

            for seed in SEEDS:
                model, _ = train_head(bank, HeadConfig(fusion=fusion, loss="hier", use_score=False), tr,
                                      seed, val_fn=vfn)
                lm, _ = predict(model, bank, te_v)
                seeds_ver.append({"auroc": float(roc_auc_score(bank.y_m[te_v].numpy(), lm)),
                                  "ap": float(average_precision_score(bank.y_m[te_v].numpy(), lm))})
                _, la_v = predict(model, bank, va_s)
                tau = best_ba_threshold(bank.y_a[va_s].numpy(), sigmoid(la_v))
                _, la = predict(model, bank, te_s)
                seeds_sub.append(oracle_subtype(bank.y_a[te_s].numpy(), sigmoid(la), tau))
            res[fusion] = {"oracle_verification_test": aggregate(seeds_ver),
                           "oracle_subtype_test": aggregate(seeds_sub)}
        res["loto_erm_wce"] = loto(bank, {"erm_wce": {}})["erm_wce"]
        out[backbone] = res
        print(f"A10 {backbone}: {json.dumps({k: v for k, v in res.items() if k != 'loto_erm_wce'})[:400]}", flush=True)
    return out


def export_predictions(bank: Bank, ev: Evaluator, predictor: Predictor, th: dict, cal: dict) -> None:
    """Viewer-compatible CSV/JSON of the final pipeline on the test partition."""

    idx = ev.idx["test"]
    lm, la = predictor(bank, idx)
    t_m, t_a = cal["temperature_m"], cal["temperature_a"]
    pm, pa = sigmoid(lm / t_m), sigmoid(la / t_a)
    tau_m = sigmoid(np.log(th["tau_m"] / (1 - th["tau_m"])) / t_m)
    tau_a = sigmoid(np.log(th["tau_a"] / (1 - th["tau_a"])) / t_a)
    c = bank.cand.loc[idx]
    review = (np.abs(pm - tau_m) < 0.05) | ((pm >= tau_m) & (np.abs(pa - tau_a) < 0.05))
    frame = pd.DataFrame({
        "image_id": c["file_name"].to_numpy(), "x": c["x"].round(1).to_numpy(), "y": c["y"].round(1).to_numpy(),
        "proposal_probability": c["det_score"].round(4).to_numpy(),
        "verification_probability": pm.round(4),
        "background_probability": (1 - pm).round(4),
        "normal_probability": (pm * (1 - pa)).round(4),
        "atypical_probability": (pm * pa).round(4),
        "predicted_class": np.where(pm < tau_m, "background", np.where(pa >= tau_a, "atypical", "normal")),
        "review_required": review,
        "tumor_type": c["tumor_type"].to_numpy(),
        "ground_truth": np.where(c["is_mitosis"] == 0, "background",
                                 np.where(c["subtype_label"] == 1, "atypical", "normal")),
    })
    out = OUT_ROOT / "final_test_predictions.csv"
    frame.to_csv(out, index=False)
    accepted = frame[frame["predicted_class"] != "background"]
    accepted.drop(columns=["ground_truth"]).to_json(OUT_ROOT / "final_test_predictions_viewer.json",
                                                    orient="records", indent=1)


if __name__ == "__main__":
    raise SystemExit(main())
