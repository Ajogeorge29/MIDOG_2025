"""Best-model campaign: logit ensembles of adapted encoders, scored by the project's own evaluator.

Every adapted model saved logits for the same 16,040 evaluation rows (validation, calibration and test
proposals plus annotated objects), so an ensemble is the mean of member logits fed to the unchanged
``Evaluator`` (same thresholds rules: tau_M maximises validation detection F1, tau_A validation joint AMF
F1, the oracle subtype threshold validation balanced accuracy). No test number enters any choice:

* the ensembles are declared up front (``ENSEMBLES``) and all are reported;
* the "selected" ensemble is the one with the best validation objective, declared in ``SELECTION``.

Each ensemble is also compared with the single-model family of its strongest member by the
specimen-level paired bootstrap used throughout (2,000 resamples, seeds averaged within resamples).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import OUT_ROOT, WORK_ROOT, write_json
from .evaluate import bootstrap_diff
from .experiments import Bank, Evaluator, amf_f1_stat, det_f1_stat, fp_mr_stat, sigmoid

FINAL = "ctx_gate_drop50"
FAMILIES = {
    "phikon_mlp": "lora_phikon_v2",
    "phikon_all": "lora_phikon_v2_all",
    "midnight_mlp": "lora_midnight",
    "midnight_all": "lora_midnight_all",
    "dinov3h_all": "lora_dinov3_vith16plus_all",
    "phikon_all_tta": "lora_phikon_v2_all_tta",
    "dinov3h_all_tta": "lora_dinov3_vith16plus_all_tta",
    "midnight_all_tta": "lora_midnight_all_tta",
    "dinov3h_all_soft": "lora_dinov3_vith16plus_all_soft",
    "dinov3h_all_soft_tta": "lora_dinov3_vith16plus_all_soft_tta",
}
# Round 1, declared 9 Dec before any ensemble was scored. Every ensemble is reported.
ENSEMBLES = {
    "midnight_mlp_x3": ["midnight_mlp"],
    "midnight_all_x3": ["midnight_all"],
    "midnight_x6": ["midnight_mlp", "midnight_all"],
    "midnight_mlp+phikon_all_x6": ["midnight_mlp", "phikon_all"],
    "adapted_final_all": ["phikon_mlp", "phikon_all", "midnight_mlp", "midnight_all"],
    "best_per_encoder_x6": ["midnight_all", "phikon_all"],
}
# Round 2, declared 10 Dec after the DINOv3-H+ single models were scored (disclosed in the report).
# Every ensemble is reported.
ENSEMBLES_ROUND2 = {
    "dinov3h_x3": ["dinov3h_all"],
    "dinov3h_tta_x3": ["dinov3h_all_tta"],
    "phikon_all_tta_x3": ["phikon_all_tta"],
    "dinov3h+midnight_mlp_x6": ["dinov3h_all", "midnight_mlp"],
    "dinov3h+midnight_all_x6": ["dinov3h_all", "midnight_all"],
    "dinov3h+phikon_all_x6": ["dinov3h_all", "phikon_all"],
    "three_encoders_x9": ["dinov3h_all", "midnight_all", "phikon_all"],
    "three_encoders_mlp_midnight_x9": ["dinov3h_all", "midnight_mlp", "phikon_all"],
    "all_adapted_x15": ["phikon_mlp", "phikon_all", "midnight_mlp", "midnight_all", "dinov3h_all"],
    "three_encoders_tta_x9": ["dinov3h_all_tta", "midnight_all_tta", "phikon_all_tta"],
}
# Round 3, declared 10 Dec 21:30 after the soft-label (vote-fraction) DINOv3-H+ seeds 0-1 were scored
# singly and before any soft-label TTA or soft-label ensemble was scored (disclosed in the report).
# Every ensemble is reported.
ENSEMBLES_ROUND3 = {
    "dinov3h_soft_x3": ["dinov3h_all_soft"],
    "dinov3h_soft_tta_x3": ["dinov3h_all_soft_tta"],
    "dinov3h_hard+soft_tta_x6": ["dinov3h_all_tta", "dinov3h_all_soft_tta"],
    "three_encoders_soft_tta_x9": ["dinov3h_all_soft_tta", "midnight_all_tta", "phikon_all_tta"],
}
SELECTION = ("validation objective = verification AP (validation proposals) + subtype AUROC "
             "(validation oracle mitoses) + joint AMF AP (validation proposals); the third term is the "
             "precision-recall term recommended in report section 6, because the first two saturate")
OUT = OUT_ROOT / "experiments" / "ensembles"
CACHE = WORK_ROOT / "ensembles"  # member-averaged logits and raw counts (not tracked)


def member_files(family: str, seeds=(0, 1, 2)) -> list:
    d = WORK_ROOT / FAMILIES[family] / "logits"
    return [d / f"{FINAL}__seed{s}.npz" for s in seeds if (d / f"{FINAL}__seed{s}.npz").exists()]


def raw_files(family: str, seeds=(0, 1, 2)) -> list:
    d = WORK_ROOT / FAMILIES[family] / "raw"
    return [d / f"{FINAL}__seed{s}.pkl" for s in seeds if (d / f"{FINAL}__seed{s}.pkl").exists()]


class Fixed:
    """Evaluator-compatible predictor returning precomputed (ensembled) logits."""

    def __init__(self, rows: np.ndarray, lm: np.ndarray, la: np.ndarray) -> None:
        self.lookup = {int(r): i for i, r in enumerate(rows)}
        self.lm, self.la = lm, la

    def __call__(self, bank, idx, context_override=None):
        if context_override is not None:
            raise RuntimeError("cached-logit ensembles cannot run the context-swap diagnostic")
        sel = [self.lookup[int(i)] for i in idx]
        return self.lm[sel], self.la[sel]


def load_members(families: list) -> tuple[np.ndarray, list, list]:
    files = [f for fam in families for f in member_files(fam)]
    zs = [np.load(f) for f in files]
    rows = zs[0]["rows"]
    for z in zs[1:]:
        if not np.array_equal(z["rows"], rows):
            raise RuntimeError("members were evaluated on different rows")
    return rows, [z["logit_m"] for z in zs], [z["logit_a"] for z in zs]


def validation_objective(bank: Bank, ev: Evaluator, pred: Fixed) -> dict:
    idx = ev.idx["validation"]
    lm, la = pred(bank, idx)
    ver_ap = average_precision_score(bank.y_m[idx].numpy(), lm)
    joint_y = ((bank.y_m[idx] > 0) & (bank.y_a[idx] > 0)).numpy()
    joint_ap = average_precision_score(joint_y, sigmoid(lm) * sigmoid(la))
    sidx = ev.oracle_sub["validation"]
    _, las = pred(bank, sidx)
    sub_auroc = roc_auc_score(bank.y_a[sidx].numpy(), las)
    return {"verification_ap": float(ver_ap), "subtype_auroc": float(sub_auroc),
            "joint_amf_ap": float(joint_ap), "objective": float(ver_ap + sub_auroc + joint_ap)}


def run_ensemble(bank: Bank, ev: Evaluator, name: str, families: list) -> tuple[dict, dict]:
    rows, lms, las = load_members(families)
    pred = Fixed(rows, np.mean(lms, 0), np.mean(las, 0))
    res, raw = ev.run(pred)
    res["validation"] = validation_objective(bank, ev, pred)
    res["members"] = {fam: len(member_files(fam)) for fam in families}
    pd.to_pickle(raw, CACHE / "raw" / f"{name}.pkl")
    np.savez_compressed(CACHE / "logits" / f"{name}.npz", rows=rows, logit_m=pred.lm, logit_a=pred.la)
    return res, raw


def paired_vs_family(ev: Evaluator, raw: dict, la_ens: np.ndarray, rows: np.ndarray, family: str | None) -> dict:
    """Ensemble (one model) minus the seed-averaged single-model family, specimen-level bootstrap;
    with ``family=None``, the ensemble's own 95% CIs for the headline metrics."""
    theirs = [pd.read_pickle(f) for f in raw_files(family)] if family else []
    y = np.asarray(raw["oracle_y"])
    if any(not np.array_equal(y, np.asarray(r["oracle_y"])) for r in theirs):
        raise RuntimeError("oracle test objects differ")
    lookup = {int(r): i for i, r in enumerate(rows)}
    sel_rows = [lookup[int(r)] for r in ev.oracle_sub["test"]]
    la_mine = la_ens[sel_rows]
    la_theirs = []
    for f in (member_files(family) if family else []):
        z = np.load(f)
        pos = {int(r): i for i, r in enumerate(z["rows"])}
        la_theirs.append(z["logit_a"][[pos[int(r)] for r in ev.oracle_sub["test"]]])
    n_img = len(raw["counts"]["det_tp"])
    members = [np.flatnonzero(ev.test_sub_img == k) for k in range(n_img)]

    def pick(idx):
        return np.concatenate([members[k] for k in idx])

    def ba(raws, idx):
        sel = pick(idx)
        yy = y[sel] > 0.5
        return float(np.mean([0.5 * (np.asarray(r["oracle_pred"])[sel][yy].mean()
                                     + (~np.asarray(r["oracle_pred"])[sel][~yy]).mean()) for r in raws]))

    def auroc(logit_list, idx):
        sel = pick(idx)
        return float(np.mean([roc_auc_score(y[sel], la[sel]) for la in logit_list]))

    mine = [raw]
    if family is None:  # absolute specimen-level CIs for this ensemble alone
        stats = {"detection_f1": lambda i: det_f1_stat(mine, i), "joint_amf_f1": lambda i: amf_f1_stat(mine, i),
                 "oracle_subtype_ba": lambda i: ba(mine, i), "oracle_subtype_auroc": lambda i: auroc([la_mine], i)}
        return {k: bootstrap_diff(fn, n_img)["ci95"] for k, fn in stats.items()}
    tests = {
        "joint_amf_f1": lambda i: amf_f1_stat(mine, i) - amf_f1_stat(theirs, i),
        "detection_f1": lambda i: det_f1_stat(mine, i) - det_f1_stat(theirs, i),
        "fp_at_matched_recall_reduction": lambda i: fp_mr_stat(theirs, i) - fp_mr_stat(mine, i),
        "oracle_subtype_ba": lambda i: ba(mine, i) - ba(theirs, i),
        "oracle_subtype_auroc": lambda i: auroc([la_mine], i) - auroc(la_theirs, i),
    }
    out = {k: bootstrap_diff(fn, n_img) for k, fn in tests.items()}
    out["_meta"] = {"against_family": family, "against_seeds": len(theirs),
                    "note": "ensemble vs seed-averaged single models; unadjusted; one-sided p for estimate > 0"}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", default="phikon_v2", help="Bank feature set (only the context view is read)")
    parser.add_argument("--reference", default="midnight_mlp,dinov3h_all",
                        help="single-model families the ensembles are compared with (comma list)")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ("raw", "logits"):
        (CACHE / sub).mkdir(parents=True, exist_ok=True)
    bank = Bank(args.backbone)
    ev = Evaluator(bank)
    results = {}
    for name, families in {**ENSEMBLES, **ENSEMBLES_ROUND2, **ENSEMBLES_ROUND3}.items():
        if not all(len(member_files(f)) == 3 for f in families):
            print(f"skip {name}: members missing", flush=True)
            continue
        res, raw = run_ensemble(bank, ev, name, families)
        z = np.load(CACHE / "logits" / f"{name}.npz")
        for ref in args.reference.split(","):
            if len(member_files(ref)) == 3:
                res["paired_vs_" + ref] = paired_vs_family(ev, raw, z["logit_a"], z["rows"], ref)
        res["ci95_specimen_bootstrap"] = paired_vs_family(ev, raw, z["logit_a"], z["rows"], None)
        results[name] = res
        t, o = res["test"], res["oracle_subtype_test"]
        print(f"== {name}: val obj {res['validation']['objective']:.4f} | test detF1 {t['det_f1']:.4f} "
              f"amfF1 {t['amf_f1']:.4f} jointAP {res['test_joint_amf_ap']:.4f} BA {o['balanced_accuracy']:.4f} "
              f"AUROC {o['auroc']:.4f} PR-AUC {o['pr_auc']:.4f} verAUROC {res['oracle_verification_test']['auroc']:.4f}",
              flush=True)
    selected = max(results, key=lambda k: results[k]["validation"]["objective"])
    results["_selection"] = {"rule": SELECTION, "selected": selected,
                             "objectives": {k: v["validation"]["objective"] for k, v in results.items()
                                            if not k.startswith("_")}}
    write_json(OUT / "ensemble_results.json", results)
    print(json.dumps(results["_selection"], indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
