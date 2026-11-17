"""LoRA adaptation of the shared DINOv3 encoder with the hierarchical objective.

The local branch is fine-tuned end-to-end through LoRA adapters (rank 8 on
qkv/proj of every block); the context branch stays a lightweight projection of
frozen context embeddings, as permitted by the methodology (sec. 3, item 2).
The head is warm-started from the frozen-feature final model (seed 0), and the
LoRA "B" matrices start at zero, so training begins exactly at the frozen
solution: any change is attributable to encoder adaptation.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from .common import LOCAL_FOV_UM, MODEL_ROOT, OUT_ROOT, physical_crop, seed_everything, write_json
from .detector import stain_jitter
from .experiments import (
    SEEDS,
    Bank,
    Evaluator,
    HeadConfig,
    Predictor,
    aggregate,
    fit_variant,
)
from .features import CROP_PX, FEATURE_DIR, embed_tokens, load_encoder
from .heads import MitoGuardHead, objective


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale


def add_lora(model: nn.Module, rank: int) -> list[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for block in model.blocks:
        for parent, name in ((block.attn, "qkv"), (block.attn, "proj")):
            lora = LoRALinear(getattr(parent, name), rank)
            setattr(parent, name, lora)
            params += [lora.a, lora.b]
    return params


class LocalCrops(Dataset):
    def __init__(self, cand: pd.DataFrame, rows: np.ndarray, mean, std, augment: bool, seed: int):
        self.meta = cand.loc[rows, ["file_name", "x", "y", "mpp"]].to_numpy()
        self.rows = rows
        self.mean = np.asarray(mean, np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, np.float32).reshape(3, 1, 1)
        self.augment, self.seed = augment, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        f, x, y, mpp = self.meta[i]
        crop = physical_crop(f, x, y, LOCAL_FOV_UM, float(mpp), CROP_PX).astype(np.float32) / 255
        if self.augment:
            rng = np.random.default_rng(self.seed * 100_003 + i)
            crop = np.rot90(crop, int(rng.integers(4)))
            if rng.random() < 0.5:
                crop = crop[:, ::-1]
            crop = stain_jitter(np.ascontiguousarray(crop), rng, strength=0.05)
        chw = (np.ascontiguousarray(crop).transpose(2, 0, 1) - self.mean) / self.std
        return torch.from_numpy(chw.astype(np.float32)), int(self.rows[i])


def encode_rows(encoder, cand, rows, mean, std, workers, batch=96) -> np.ndarray:
    encoder.eval()
    out = np.zeros((len(rows), 768), np.float32)
    loader = DataLoader(LocalCrops(cand, rows, mean, std, False, 0), batch_size=batch,
                        num_workers=workers)
    pos = 0
    with torch.inference_mode():
        for x, _ in loader:
            out[pos : pos + len(x)] = embed_tokens(encoder, x).numpy()
            pos += len(x)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--samples-per-epoch", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr-lora", type=float, default=5e-5)
    parser.add_argument("--lr-head", type=float, default=2e-4)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    seed_everything(0)
    results = json.loads((OUT_ROOT / "experiments" / "ablation_results.json").read_text())
    final = results["_final_model"]
    cfg = HeadConfig(fusion="gate", loss="hier", context_dropout=final["context_dropout"])

    bank = Bank("dinov3_vits16")
    ev = Evaluator(bank)
    frozen, _ = fit_variant(bank, {"cfg": cfg}, 0)  # warm start = frozen final, seed 0
    head: MitoGuardHead = copy.deepcopy(frozen.verifier)
    encoder, mean, std = load_encoder("dinov3_vits16")
    lora_params = add_lora(encoder, args.rank)
    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr_lora},
                             {"params": head.parameters(), "lr": args.lr_head}], weight_decay=0.01)
    train_idx = bank.train_rows("ordinary", 0)
    ma, ya = bank.m_a[train_idx], bank.y_a[train_idx]
    pos_weight_a = float(((ma > 0) & (ya < 0.5)).sum() / max(1, ((ma > 0) & (ya > 0.5)).sum()))

    # Validation subset for per-epoch model selection (fixed, specimen-disjoint).
    rng = np.random.default_rng(0)
    val_prop = ev.idx["validation"]
    val_prop = val_prop[rng.permutation(len(val_prop))[:2500]]
    val_sub = ev.oracle_sub["validation"]

    def val_composite():
        z_p = torch.from_numpy(encode_rows(encoder, bank.cand, val_prop, mean, std, args.workers))
        z_s = torch.from_numpy(encode_rows(encoder, bank.cand, val_sub, mean, std, args.workers))
        head.eval()
        with torch.no_grad():
            lm = head(z_p, bank.context[val_prop], score=bank.score[val_prop])["logit_m"].numpy()
            la = head(z_s, bank.context[val_sub], score=bank.score[val_sub])["logit_a"].numpy()
        return float(average_precision_score(bank.y_m[val_prop].numpy(), lm)
                     + roc_auc_score(bank.y_a[val_sub].numpy(), la))

    history = [{"epoch": 0, "val_composite": val_composite()}]
    print("epoch 0 (frozen warm start) val", history[-1], flush=True)
    best = history[-1]["val_composite"]
    best_state = (copy.deepcopy(head.state_dict()),
                  {id(p): p.detach().clone() for p in lora_params})
    started = time.perf_counter()
    total_steps = args.epochs * (args.samples_per_epoch // args.batch)
    step = 0
    for epoch in range(1, args.epochs + 1):
        rows = rng.choice(train_idx, size=args.samples_per_epoch, replace=False)
        loader = DataLoader(LocalCrops(bank.cand, rows, mean, std, True, epoch), batch_size=args.batch,
                            shuffle=False, num_workers=args.workers, drop_last=True)
        encoder.train()
        head.train()
        for x, b in loader:
            scale = 0.5 * (1 + math.cos(math.pi * step / total_steps))
            for g, base in zip(opt.param_groups, (args.lr_lora, args.lr_head), strict=True):
                g["lr"] = base * scale
            step += 1
            z = embed_tokens(encoder, x)
            keep = (torch.rand(len(b)) >= cfg.context_dropout).float() if cfg.context_dropout else None
            out = head(z, bank.context[b], keep, score=bank.score[b])
            data = {"y_m": bank.y_m[b], "m_v": torch.ones(len(b)), "y_a": bank.y_a[b],
                    "m_a": bank.m_a[b], "group": bank.group[b]}
            loss, _ = objective(out, data, cfg, pos_weight_a)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 25 == 0:
                print(f"epoch {epoch} step {step}/{total_steps} loss {float(loss):.4f} "
                      f"{(time.perf_counter() - started) / step:.2f}s/step", flush=True)
        score = val_composite()
        history.append({"epoch": epoch, "val_composite": score})
        print("epoch", epoch, "val", score, flush=True)
        if score > best:
            best = score
            best_state = (copy.deepcopy(head.state_dict()),
                          {id(p): p.detach().clone() for p in lora_params})
    head.load_state_dict(best_state[0])
    with torch.no_grad():
        for p in lora_params:
            p.copy_(best_state[1][id(p)])
    torch.save({"head": head.state_dict(),
                "lora": [p.detach() for p in lora_params]}, MODEL_ROOT / "lora_final_seed0.pt")

    # Re-encode every evaluation row with the adapted encoder; reuse the evaluator.
    eval_rows = np.unique(np.concatenate([ev.idx[p] for p in ev.idx]
                                         + [ev.oracle_sub[p] for p in ev.oracle_sub]
                                         + [ev.oracle_ver[p] for p in ev.oracle_ver]))
    print("encoding eval rows", len(eval_rows), flush=True)
    z = encode_rows(encoder, bank.cand, eval_rows, mean, std, args.workers)
    np.save(FEATURE_DIR / "dinov3_vits16_lora__local__eval.npy", z.astype(np.float16))
    np.save(FEATURE_DIR / "dinov3_vits16_lora__local__eval.rows.npy", eval_rows)
    frozen_eval, _ = ev.run(frozen)
    bank.local[torch.from_numpy(eval_rows)] = torch.from_numpy(z)
    lora_eval, _ = ev.run(Predictor(head))
    summary = {
        "config": vars(args), "context_dropout": cfg.context_dropout,
        "train_minutes": (time.perf_counter() - started) / 60,
        "val_history": history,
        "frozen_seed0": {k: frozen_eval[k] for k in ("test", "oracle_subtype_test",
                                                     "oracle_verification_test", "thresholds")},
        "lora_seed0": {k: lora_eval[k] for k in ("test", "oracle_subtype_test",
                                                 "oracle_verification_test", "thresholds",
                                                 "test_by_tumor", "oracle_subtype_by_tumor")},
        "note": "single seed (compute bound); compare against frozen seed 0 with identical head init",
    }
    write_json(OUT_ROOT / "experiments" / "lora_finetune.json", summary)
    print(json.dumps({k: summary[k] for k in ("frozen_seed0", "lora_seed0")}, default=str)[:3000])
    _ = SEEDS, aggregate
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
