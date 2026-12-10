"""Best-model campaign: dihedral test-time augmentation (TTA) for saved adapted models.

Each saved LoRA model re-encodes the same 16,040 evaluation rows under the 8 dihedral transforms of
the local crop (the transforms it saw in training); head logits are averaged over transforms. The
frozen context embedding and detector score are unchanged. Results go to a sibling namespace
``<tag>_tta`` (logits, raw counts, run JSONs) so ``gpu_ensemble`` can use TTA families, and are
scored by the unchanged ``Evaluator`` (validation-only threshold rules).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import gpu_lora as L
from .common import MODEL_ROOT, OUT_ROOT, WORK_ROOT, write_json
from .experiments import Bank, Evaluator, variant_specs
from .features import embed_tokens
from .gpu_ensemble import Fixed


def dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    x = torch.flip(x, dims=(3,)) if k >= 4 else x
    return torch.rot90(x, k % 4, dims=(2, 3))


@torch.no_grad()
def tta_logits(model: L.Adapted, bank: Bank, rows: np.ndarray, batch: int, workers: int):
    model.encoder.eval()
    model.head.eval()
    loader = DataLoader(L.Crops(bank.cand, rows, model.mean, model.std, False, 0), batch_size=batch,
                        num_workers=workers, pin_memory=True)
    lm_all, la_all, done, started = [], [], 0, time.perf_counter()
    for x, b in loader:
        x = x.cuda(non_blocking=True)
        idx = b.numpy()
        ctx, score = bank.context[idx].cuda(), bank.score[idx].cuda()
        lm = torch.zeros(len(idx), device="cuda")
        la = torch.zeros(len(idx), device="cuda")
        for k in range(8):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = embed_tokens(model.encoder, dihedral(x, k))
            o = model.head(z.float(), ctx, score=score)
            lm += o["logit_m"].float()
            la += o["logit_a"].float()
        lm_all.append((lm / 8).cpu().numpy())
        la_all.append((la / 8).cpu().numpy())
        done += len(idx)
        if len(lm_all) % 20 == 0:
            print(f"  {done}/{len(rows)} rows, {done / (time.perf_counter() - started):.1f} rows/s", flush=True)
    return np.concatenate(lm_all), np.concatenate(la_all)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--lora-scope", default="mlp")
    parser.add_argument("--variant", default="ctx_gate_drop50")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--soft-labels", action="store_true",
                        help="use the models trained on expert vote fractions (namespace suffix _soft)")
    args = parser.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = True
    L.configure(args.backbone, args.lora_scope, soft=args.soft_labels)
    src_tag = L.TAG
    tag = f"{src_tag}_tta"
    run_dir = OUT_ROOT / "experiments" / tag / "runs"
    logit_dir, raw_dir = WORK_ROOT / tag / "logits", WORK_ROOT / tag / "raw"
    for d in (run_dir, logit_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)
    bank = Bank(args.backbone)
    ev = Evaluator(bank)
    rows = L.needed_rows(bank, ev)
    spec = variant_specs()[args.variant]
    if spec.get("cascade"):
        raise SystemExit("TTA is implemented for single-model (non-cascade) variants")
    for seed in (int(s) for s in args.seeds.split(",")):
        out_json = run_dir / f"{args.variant}__seed{seed}.json"
        if out_json.exists():
            print(f"skip seed {seed}: done", flush=True)
            continue
        ckpt = MODEL_ROOT / f"{src_tag}_{args.variant}_seed{seed}.pt"
        if not ckpt.exists():
            print(f"skip seed {seed}: no checkpoint {ckpt.name}", flush=True)
            continue
        started = time.perf_counter()
        model = L.Adapted(args.backbone, spec["cfg"], args.rank, args.alpha, args.lora_scope).cuda()
        model.load(torch.load(ckpt))
        # Sanity check: the untransformed pass must reproduce the cached single-view logits.
        ref = np.load(WORK_ROOT / src_tag / "logits" / f"{args.variant}__seed{seed}.npz")
        if not np.array_equal(ref["rows"], rows):
            raise RuntimeError("cached rows differ from the evaluator's rows")
        probe = rows[:256]
        z = L.encode(model, bank.cand, probe, argparse.Namespace(eval_batch=args.batch, workers=args.workers))
        lm0, _ = L.head_logits(model, bank, z, probe)
        drift = float(np.abs(lm0 - ref["logit_m"][:256]).max())
        print(f"seed {seed}: single-view reproduction max |dlogit| = {drift:.4f}", flush=True)
        lm, la = tta_logits(model, bank, rows, args.batch, args.workers)
        np.savez_compressed(logit_dir / f"{args.variant}__seed{seed}.npz", rows=rows, logit_m=lm, logit_a=la)
        res, raw = ev.run(Fixed(rows, lm, la))
        res["tta"] = {"transforms": 8, "source": src_tag, "single_view_drift": drift,
                      "minutes": (time.perf_counter() - started) / 60}
        pd.to_pickle(raw, raw_dir / f"{args.variant}__seed{seed}.pkl")
        write_json(out_json, res)
        t, o = res["test"], res["oracle_subtype_test"]
        print(f"== {tag} seed {seed}: detF1 {t['det_f1']:.4f} amfF1 {t['amf_f1']:.4f} "
              f"jointAP {res['test_joint_amf_ap']:.4f} BA {o['balanced_accuracy']:.4f} AUROC {o['auroc']:.4f} "
              f"({res['tta']['minutes']:.1f} min)", flush=True)
        del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
