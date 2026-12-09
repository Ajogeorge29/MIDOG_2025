"""How well do the pathologists agree with each other on atypia, and where does the model sit?

The Track 2 labels are a vote: experts 1 and 2 label every figure, expert 3 labels a subset, and the
published label is the majority. On the 1,527 test mitoses this module reports

* each expert's agreement with the published majority (an optimistic ceiling: they are part of it);
* expert 1 versus expert 2 (balanced accuracy with either as reference, Cohen's kappa);
* the model versus each expert, with the same measures, so model-vs-expert can be read against
  expert-vs-expert agreement.

Model predictions are binarised at the validation-selected threshold stored with each result.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score

from .common import OUT_ROOT, REPO_ROOT, WORK_ROOT, write_json
from .experiments import Bank, Evaluator

TRACK2 = REPO_ROOT / "data" / "raw" / "track2" / "MIDOG25_Atypical_Classification_Train_Set.csv"


def expert_votes(bank: Bank, rows: np.ndarray) -> pd.DataFrame:
    objs = pd.read_pickle(WORK_ROOT / "registry_objects.pkl").set_index("object_id")
    t2 = pd.read_csv(TRACK2).set_index("image_id")
    oid = bank.cand.loc[rows, "object_id"].to_numpy()
    img = objs.loc[oid, "t2_image_id"].to_numpy()
    if pd.isna(img).any():
        raise RuntimeError(f"{int(pd.isna(img).sum())} test mitoses lack a Track 2 record")
    v = t2.loc[img, ["expert1", "expert2", "expert3", "majority"]].reset_index(drop=True)
    return v.apply(lambda c: c.map({"AMF": 1, "NMF": 0}))


def agreement(ref: np.ndarray, pred: np.ndarray) -> dict:
    return {"balanced_accuracy": float(balanced_accuracy_score(ref, pred)),
            "kappa": float(cohen_kappa_score(ref, pred)),
            "sensitivity": float(pred[ref == 1].mean()), "specificity": float(1 - pred[ref == 0].mean())}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="lora_midnight/ctx_gate_drop50__seed0,ensembles/midnight_mlp_x3",
                        help="comma list of <namespace>/<name> under WORK_ROOT (logits/<name>.npz and raw/<name>.pkl)")
    args = parser.parse_args(argv)
    bank = Bank("phikon_v2")
    ev = Evaluator(bank)
    rows = ev.oracle_sub["test"]
    v = expert_votes(bank, rows)
    y = bank.y_a[rows].numpy().astype(int)
    if not np.array_equal(y, v["majority"].to_numpy()):
        raise RuntimeError("published majority differs from the registry subtype label")
    e1, e2 = v["expert1"].to_numpy(), v["expert2"].to_numpy()
    out = {"n": int(len(y)), "n_atypical": int(y.sum()),
           "expert3_labelled": int(v["expert3"].notna().sum()),
           "experts_vs_majority": {"expert1": agreement(y, e1), "expert2": agreement(y, e2)},
           "expert1_vs_expert2": {"ref_expert1": agreement(e1, e2), "ref_expert2": agreement(e2, e1)},
           "models": {}}
    unanimous = (e1 == e2) & (v["expert3"].isna() | (v["expert3"].to_numpy() == e1))
    out["unanimous_fraction"] = float(unanimous.mean())
    for spec in args.models.split(","):
        ns, name = spec.split("/")
        raw = pd.read_pickle(WORK_ROOT / ns / "raw" / f"{name}.pkl")
        z = np.load(WORK_ROOT / ns / "logits" / f"{name}.npz")
        pos = {int(r): i for i, r in enumerate(z["rows"])}
        la = z["logit_a"][[pos[int(r)] for r in rows]]
        pred = np.asarray(raw["oracle_pred"]).astype(int)
        if not np.array_equal(np.asarray(raw["oracle_y"]).astype(int), y):
            raise RuntimeError(f"{spec}: oracle order differs")
        out["models"][spec] = {
            "vs_majority": agreement(y, pred), "vs_expert1": agreement(e1, pred), "vs_expert2": agreement(e2, pred),
            "auroc_vs_majority": float(roc_auc_score(y, la)), "auroc_vs_expert1": float(roc_auc_score(e1, la)),
            "auroc_vs_expert2": float(roc_auc_score(e2, la)),
            "auroc_unanimous_only": float(roc_auc_score(y[unanimous], la[unanimous])),
            "ba_unanimous_only": float(balanced_accuracy_score(y[unanimous], pred[unanimous])),
        }
    path = OUT_ROOT / "experiments" / "human_ceiling.json"
    write_json(path, out)
    print(json.dumps(out, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
