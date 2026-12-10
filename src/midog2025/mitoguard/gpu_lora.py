"""Gates C-F at GPU scale: end-to-end LoRA adaptation of a large encoder per variant.

The laptop run trained every variant on cached *frozen* ViT-S embeddings and adapted the
encoder only once (one seed, 748 steps). Here every primary variant is trained end to end:
the local branch is a LoRA-adapted large encoder read out as [CLS ; mean patch token]. LoRA
(rank 16) is placed on the MLP projections of every block (``--lora-scope mlp``, the setting of
the reported Phikon-v2 family) or on attention and MLP projections (``--lora-scope all``); the context branch is the frozen encoder's context
embedding (the methodology's "lightweight context branch"); the heads, losses, score-aware
verification, threshold rules, evaluator and statistics are the laptop run's own code
(``heads.py``, ``experiments.py``, ``evaluate.py``), so numbers are directly comparable.

Each (variant, seed) result is written as soon as it finishes, so the job can be resumed.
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

from .common import (
    LOCAL_FOV_UM,
    MODEL_ROOT,
    OUT_ROOT,
    REPO_ROOT,
    WORK_ROOT,
    physical_crop,
    seed_everything,
    write_json,
)
from .detector import stain_jitter
from .evaluate import best_ba_threshold, bootstrap_diff, holm, oracle_subtype
from .experiments import (
    Bank,
    Evaluator,
    aggregate,
    amf_f1_stat,
    calibration_and_review,
    context_swap,
    det_f1_stat,
    export_predictions,
    fp_mr_stat,
    sigmoid,
    variant_specs,
)
from .features import CROP_PX, embed_tokens, load_encoder
from .heads import HeadConfig, MitoGuardHead, objective

# Per-encoder namespaces (set by configure()) so several encoders can be run side by side.
BASE = OUT_ROOT / "experiments" / "lora"
RUN_DIR = BASE / "runs"
RAW_DIR = WORK_ROOT / "lora" / "raw"
LOGIT_DIR = WORK_ROOT / "lora" / "logits"
TAG = "lora"


def configure(backbone: str, scope: str = "mlp", soft: bool = False) -> None:
    global BASE, RUN_DIR, RAW_DIR, LOGIT_DIR, TAG
    TAG = f"lora_{backbone}" + ("" if scope == "mlp" else f"_{scope}") + ("_soft" if soft else "")
    BASE = OUT_ROOT / "experiments" / TAG
    RUN_DIR = BASE / "runs"
    RAW_DIR = WORK_ROOT / TAG / "raw"
    LOGIT_DIR = WORK_ROOT / TAG / "logits"
    for d in (RUN_DIR, RAW_DIR, LOGIT_DIR):
        d.mkdir(parents=True, exist_ok=True)
PRIMARY = ("cascade_local", "joint_hier_local", "flat3_local", "ctx_gate", "ctx_gate_drop25",
           "ctx_gate_drop50", "joint_wide_local")
# Module-name suffixes per block component, covering timm ViTs and both the older and the
# current (>= 5.x) transformers Dinov2 naming (query/key/value -> q_proj/k_proj/v_proj/o_proj,
# SwiGLU weights_in/weights_out -> gate_proj/up_proj/down_proj).
MLP_TARGETS = ("mlp.fc1", "mlp.fc2", "mlp.fc1_g", "mlp.fc1_x", "mlp.weights_in", "mlp.weights_out",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
ATTN_TARGETS = ("attn.qkv", "attn.proj", "attention.attention.query", "attention.attention.key",
                "attention.attention.value", "attention.output.dense", "attention.q_proj",
                "attention.k_proj", "attention.v_proj", "attention.o_proj")
LORA_SCOPES = {"mlp": MLP_TARGETS, "all": MLP_TARGETS + ATTN_TARGETS}


def vote_fractions(cand: pd.DataFrame, objects: pd.DataFrame, track2: pd.DataFrame) -> np.ndarray:
    """Fraction of experts voting atypical for each candidate's (matched) ground-truth mitosis.

    Annotation rows use their own ``object_id``; proposals use ``gt_object_id``. Rows without a
    subtype label get 0 (they are masked out of the subtype loss anyway). Evaluation keeps the
    published majority labels; these fractions are training targets only (``--soft-labels``)."""

    votes = track2.set_index("image_id")[["expert1", "expert2", "expert3"]].apply(
        lambda c: c.map({"AMF": 1.0, "NMF": 0.0})).mean(axis=1)
    per_object = objects.set_index("object_id")["t2_image_id"].map(votes)
    oid = np.where(cand["source"].to_numpy() == "annotation", cand["object_id"].to_numpy(),
                   cand["gt_object_id"].to_numpy())
    frac = pd.Series(oid).map(per_object).to_numpy(dtype=float)
    has_label = (cand["subtype_label"].to_numpy() >= 0) & (cand["is_mitosis"].to_numpy() == 1)
    if np.isnan(frac[has_label]).any():
        raise RuntimeError("labelled mitoses without expert votes")
    return np.where(has_label, np.nan_to_num(frac), 0.0).astype(np.float32)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale


def add_lora(model: nn.Module, rank: int, alpha: float, scope: str = "mlp") -> list[nn.Parameter]:
    targets = LORA_SCOPES[scope]
    for p in model.parameters():
        p.requires_grad_(False)
    params: list[nn.Parameter] = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(full.endswith(t) for t in targets):
                lora = LoRALinear(child, rank, alpha)
                setattr(module, child_name, lora)
                params += [lora.a, lora.b]
    if not params:
        raise RuntimeError("No LoRA targets found in encoder")
    return params


class Crops(Dataset):
    """Local 32 um crops at CROP_PX. Training adds dihedral, stain, contrast and centre jitter."""

    def __init__(self, cand: pd.DataFrame, rows: np.ndarray, mean, std, augment: bool, seed: int):
        self.meta = cand.loc[rows, ["file_name", "x", "y", "mpp"]].to_numpy()
        self.rows = np.asarray(rows)
        self.mean = np.asarray(mean, np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, np.float32).reshape(3, 1, 1)
        self.augment, self.seed = augment, seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        f, x, y, mpp = self.meta[i]
        if self.augment:
            rng = np.random.default_rng(self.seed * 100_003 + i)
            shift = rng.normal(0, 1.0 / float(mpp), size=2)  # ~1 um s.d. centre jitter
            crop = physical_crop(f, x + shift[0], y + shift[1], LOCAL_FOV_UM, float(mpp), CROP_PX)
            crop = crop.astype(np.float32) / 255.0
            crop = np.rot90(crop, int(rng.integers(4)))
            if rng.random() < 0.5:
                crop = crop[:, ::-1]
            crop = stain_jitter(np.ascontiguousarray(crop), rng, strength=0.08)
            if rng.random() < 0.3:
                m = crop.mean()
                crop = np.clip((crop - m) * rng.uniform(0.85, 1.15) + m, 0, 1)
        else:
            crop = physical_crop(f, x, y, LOCAL_FOV_UM, float(mpp), CROP_PX).astype(np.float32) / 255.0
        chw = (np.ascontiguousarray(crop).transpose(2, 0, 1) - self.mean) / self.std
        return torch.from_numpy(chw.astype(np.float32)), int(self.rows[i])


class Adapted(nn.Module):
    """LoRA encoder + MitoGuard head; ``encode`` returns [CLS ; mean patch] embeddings."""

    def __init__(self, backbone: str, cfg: HeadConfig, rank: int, alpha: float,
                 scope: str = "mlp", grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.encoder, self.mean, self.std = load_encoder(backbone)
        self.lora = add_lora(self.encoder, rank, alpha, scope)
        self.lora_modules = len(self.lora) // 2
        if grad_checkpoint:  # same maths, block activations recomputed: fits ViT-g at batch 64
            inner = getattr(self.encoder, "model", self.encoder)
            if hasattr(inner, "gradient_checkpointing_enable"):
                inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                inner.set_grad_checkpointing(True)
        dim = getattr(self.encoder, "embed_dim", None) or self.encoder.num_features
        cfg = copy.deepcopy(cfg)
        cfg.in_dim = 2 * int(dim)
        self.cfg = cfg
        self.head = MitoGuardHead(cfg)

    def trainable(self) -> tuple[list, list]:
        return self.lora, list(self.head.parameters())

    def state(self) -> dict:
        return {"lora": [p.detach().cpu().clone() for p in self.lora],
                "head": {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}}

    def load(self, state: dict) -> None:
        with torch.no_grad():
            for p, v in zip(self.lora, state["lora"], strict=True):
                p.copy_(v.to(p.device))
        self.head.load_state_dict(state["head"])


@torch.no_grad()
def encode(model: Adapted, cand: pd.DataFrame, rows: np.ndarray, args) -> torch.Tensor:
    model.encoder.eval()
    loader = DataLoader(Crops(cand, rows, model.mean, model.std, False, 0), batch_size=args.eval_batch,
                        num_workers=args.workers, pin_memory=True)
    out = []
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = embed_tokens(model.encoder, x.cuda(non_blocking=True))
        out.append(z.float())
    return torch.cat(out) if out else torch.zeros(0, model.cfg.in_dim, device="cuda")


def head_logits(model: Adapted, bank: Bank, z: torch.Tensor, idx: np.ndarray, context=None):
    model.head.eval()
    with torch.no_grad():
        ctx = (bank.context[idx] if context is None else context).cuda()
        o = model.head(z, ctx, score=bank.score[idx].cuda())
    return o["logit_m"].float().cpu().numpy(), o["logit_a"].float().cpu().numpy()


def validation_score(model: Adapted, bank: Bank, kind: str, val_rows: dict, args) -> float:
    score = 0.0
    if kind in ("joint", "verify"):
        idx = val_rows["proposals"]
        lm, _ = head_logits(model, bank, encode(model, bank.cand, idx, args), idx)
        score += average_precision_score(bank.y_m[idx].numpy(), lm)
    if kind in ("joint", "subtype"):
        idx = val_rows["subtype"]
        _, la = head_logits(model, bank, encode(model, bank.cand, idx, args), idx)
        score += roc_auc_score(bank.y_a[idx].numpy(), la)
    return float(score)


def train_model(bank: Bank, cfg: HeadConfig, kind: str, train_idx: np.ndarray, seed: int,
                val_rows: dict, args, label: str) -> tuple[Adapted, dict]:
    seed_everything(seed)
    model = Adapted(args.backbone, cfg, args.rank, args.alpha, args.lora_scope,
                    args.grad_checkpoint).cuda()
    lora_params, head_params = model.trainable()
    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
                             {"params": head_params, "lr": args.lr_head, "weight_decay": 0.05}])
    base = [g["lr"] for g in opt.param_groups]
    ma, ya = bank.m_a[train_idx], bank.y_a[train_idx]
    pos_weight_a = float(((ma > 0) & (ya < 0.5)).sum() / max(1, ((ma > 0) & (ya > 0.5)).sum()))
    steps_per_epoch = len(train_idx) // args.batch
    total = args.epochs * steps_per_epoch
    warm = max(1, int(0.03 * total))
    rng = np.random.default_rng(seed)
    best, best_state, history = -1e9, None, []
    step = 0
    started = time.perf_counter()
    for epoch in range(args.epochs):
        model.encoder.train()
        model.head.train()
        order = rng.permutation(train_idx)
        loader = DataLoader(Crops(bank.cand, order, model.mean, model.std, True, seed * 1000 + epoch),
                            batch_size=args.batch, shuffle=False, num_workers=args.workers,
                            pin_memory=True, drop_last=True, prefetch_factor=4)
        losses = []
        for x, b in loader:
            scale = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, lr in zip(opt.param_groups, base, strict=True):
                g["lr"] = lr * scale
            step += 1
            x = x.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = embed_tokens(model.encoder, x)
            keep = None
            if cfg.context_dropout > 0:
                keep = (torch.rand(len(b), device="cuda") >= cfg.context_dropout).float()
            out = model.head(z.float(), bank.context[b].cuda(), keep, score=bank.score[b].cuda())
            y_a = bank.y_a_soft[b] if getattr(args, "soft_labels", False) else bank.y_a[b]
            data = {"y_m": bank.y_m[b].cuda(), "m_v": torch.ones(len(b), device="cuda"),
                    "y_a": y_a.cuda(), "m_a": bank.m_a[b].cuda(), "group": bank.group[b].cuda()}
            if kind == "subtype":
                data["m_v"] = torch.zeros(len(b), device="cuda")
            loss, _ = objective(out, data, cfg, pos_weight_a)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            opt.step()
            losses.append(float(loss))
        val = validation_score(model, bank, kind, val_rows, args)
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "val": val})
        print(f"[{label}] epoch {epoch + 1}/{args.epochs} loss {np.mean(losses):.4f} val {val:.4f} "
              f"{(time.perf_counter() - started) / 60:.1f} min "
              f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        if val > best:
            best, best_state = val, model.state()
    model.load(best_state)
    info = {"val_history": history, "best_val": best, "pos_weight_a": pos_weight_a,
            "train_rows": int(len(train_idx)), "train_minutes": (time.perf_counter() - started) / 60,
            "trainable_params": int(sum(p.numel() for p in lora_params + head_params)),
            "lora_modules": model.lora_modules}
    return model, info


class LoRAPredictor:
    """Evaluator-compatible predictor backed by cached adapted embeddings."""

    def __init__(self, bank: Bank, verifier: Adapted, z_v: torch.Tensor, pos: dict,
                 subtyper: Adapted | None = None, z_s: torch.Tensor | None = None) -> None:
        self.bank, self.verifier, self.subtyper = bank, verifier, subtyper
        self.z_v, self.z_s, self.pos = z_v, z_s, pos

    def _z(self, z: torch.Tensor, idx: np.ndarray) -> torch.Tensor:
        return z[torch.as_tensor([self.pos[int(i)] for i in idx], device=z.device, dtype=torch.long)]

    def __call__(self, bank: Bank, idx: np.ndarray, context_override=None):
        lm, la = head_logits(self.verifier, bank, self._z(self.z_v, idx), idx, context_override)
        if self.subtyper is not None:
            _, la = head_logits(self.subtyper, bank, self._z(self.z_s, idx), idx, context_override)
        return lm, la


def needed_rows(bank: Bank, ev: Evaluator) -> np.ndarray:
    parts = [ev.idx[p] for p in ev.idx] + [ev.oracle_sub[p] for p in ev.oracle_sub]
    parts += [ev.oracle_ver[p] for p in ev.oracle_ver] + [bank.rows("test", "annotation")]
    parts += [bank.rows("test", "proposal", (bank.cand["gt_kind"] == "unmatched").to_numpy())]
    return np.unique(np.concatenate(parts))


def fit_and_evaluate(bank: Bank, ev: Evaluator, name: str, spec: dict, seed: int, args) -> dict:
    run_path = RUN_DIR / f"{name}__seed{seed}.json"
    if run_path.exists():
        return json.loads(run_path.read_text())
    train_idx = bank.train_rows(spec.get("mining", "ordinary"), seed)
    val_rows = {"proposals": ev.idx["validation"], "subtype": ev.oracle_sub["validation"]}
    rows = needed_rows(bank, ev)
    pos = {int(r): i for i, r in enumerate(rows)}
    cfg = spec["cfg"]
    if spec.get("cascade"):
        ver, i1 = train_model(bank, _with(cfg, loss="verify_only"), "verify", train_idx, seed, val_rows,
                              args, f"{name}/verifier/s{seed}")
        z_v = encode(ver, bank.cand, rows, args)
        sub_idx = train_idx[(bank.m_a.numpy() > 0)[train_idx]]
        sub, i2 = train_model(bank, _with(cfg, loss="subtype_only", fusion="local"), "subtype", sub_idx,
                              seed, val_rows, args, f"{name}/subtyper/s{seed}")
        z_s = encode(sub, bank.cand, rows, args)
        predictor = LoRAPredictor(bank, ver, z_v, pos, sub, z_s)
        info = {"verifier": i1, "subtyper": i2}
        best_val = i1["best_val"] + i2["best_val"]
        torch.save({"verifier": ver.state(), "subtyper": sub.state()}, MODEL_ROOT / f"{TAG}_{name}_seed{seed}.pt")
    else:
        model, info = train_model(bank, cfg, "joint", train_idx, seed, val_rows, args, f"{name}/s{seed}")
        z = encode(model, bank.cand, rows, args)
        predictor = LoRAPredictor(bank, model, z, pos)
        best_val = info["best_val"]
        torch.save(model.state(), MODEL_ROOT / f"{TAG}_{name}_seed{seed}.pt")
    res, raw = ev.run(predictor)
    res["val_composite"] = best_val
    res["train_info"] = info
    # Context-swap diagnostic and gate statistics for context variants (cheap: cached z).
    if cfg.fusion in ("concat", "gate"):
        res["context_swap"] = context_swap(bank, predictor, res["thresholds"]["tau_m"])
    # Persist logits for every evaluated row (ensembles, calibration plots, error analysis).
    lm, la = predictor(bank, rows)
    LOGIT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(LOGIT_DIR / f"{name}__seed{seed}.npz", rows=rows, logit_m=lm, logit_a=la)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(raw, RAW_DIR / f"{name}__seed{seed}.pkl")
    write_json(run_path, res)
    t = res["test"]
    print(f"== {name} seed {seed}: detF1 {t['det_f1']:.4f} amfF1 {t['amf_f1']:.4f} "
          f"BA {res['oracle_subtype_test']['balanced_accuracy']:.4f} "
          f"AUROC {res['oracle_subtype_test']['auroc']:.4f} FP@R {res['test_matched_recall']['fp_total']:.0f}",
          flush=True)
    del predictor
    torch.cuda.empty_cache()
    return res


def _with(cfg: HeadConfig, **kw) -> HeadConfig:
    c = copy.deepcopy(cfg)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def load_raw(name: str, seeds) -> list:
    return [pd.read_pickle(RAW_DIR / f"{name}__seed{s}.pkl") for s in seeds]


def summarise(seeds, names) -> dict:
    results = {}
    for name in names:
        per_seed = [json.loads((RUN_DIR / f"{name}__seed{s}.json").read_text()) for s in seeds
                    if (RUN_DIR / f"{name}__seed{s}.json").exists()]
        if not per_seed:
            continue
        clean = [{k: v for k, v in r.items() if k not in ("train_info", "context_swap")} for r in per_seed]
        results[name] = aggregate(clean)
        results[name]["per_seed_test"] = [r["test"] for r in per_seed]
        results[name]["val_composite_seeds"] = [r["val_composite"] for r in per_seed]
        results[name]["seeds"] = len(per_seed)
        if "context_swap" in per_seed[0]:
            results[name]["context_swap_seed0"] = per_seed[0]["context_swap"]
    return results


def statistics(seeds, final_name: str) -> dict:
    raws = {n: load_raw(n, seeds) for n in PRIMARY}
    n_img = len(raws["joint_hier_local"][0]["counts"]["det_tp"])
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
        "final_vs_cascade_amfF1": bootstrap_diff(lambda i: amf_f1_stat(raws[final_name], i) - amf_f1_stat(raws["cascade_local"], i), n_img),
        "final_vs_cascade_detF1": bootstrap_diff(lambda i: det_f1_stat(raws[final_name], i) - det_f1_stat(raws["cascade_local"], i), n_img),
        "drop50_vs_gate_FP_at_matched_recall": bootstrap_diff(lambda i: fp_mr_stat(raws["ctx_gate"], i) - fp_mr_stat(raws["ctx_gate_drop50"], i), n_img),
    }
    return {"primary": primary, "secondary_unadjusted": secondary}


def compare_namespaces(ev: Evaluator, name: str, seeds, other_tag: str, other_seeds) -> dict:
    """Specimen-level paired bootstrap of configuration ``name`` in this namespace against the
    same configuration in ``other_tag`` (adapter placement, encoder). Seeds are averaged within
    each resample, as in ``statistics``; positive estimates favour this namespace."""

    mine = load_raw(name, seeds)
    theirs = [pd.read_pickle(WORK_ROOT / other_tag / "raw" / f"{name}__seed{s}.pkl") for s in other_seeds]
    y = np.asarray(mine[0]["oracle_y"])
    if any(not np.array_equal(y, np.asarray(r["oracle_y"])) for r in mine + theirs):
        raise RuntimeError("oracle test objects differ between namespaces")
    rows = ev.oracle_sub["test"]
    n_img = len(mine[0]["counts"]["det_tp"])
    members = [np.flatnonzero(ev.test_sub_img == k) for k in range(n_img)]

    def oracle_logits(directory, seed):
        z = np.load(directory / f"{name}__seed{seed}.npz")
        pos = {int(r): i for i, r in enumerate(z["rows"])}
        return z["logit_a"][[pos[int(r)] for r in rows]]

    la_mine = [oracle_logits(LOGIT_DIR, s) for s in seeds]
    la_theirs = [oracle_logits(WORK_ROOT / other_tag / "logits", s) for s in other_seeds]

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

    tests = {
        "joint_amf_f1": lambda i: amf_f1_stat(mine, i) - amf_f1_stat(theirs, i),
        "detection_f1": lambda i: det_f1_stat(mine, i) - det_f1_stat(theirs, i),
        "fp_at_matched_recall_reduction": lambda i: fp_mr_stat(theirs, i) - fp_mr_stat(mine, i),
        "oracle_subtype_ba": lambda i: ba(mine, i) - ba(theirs, i),
        "oracle_subtype_auroc": lambda i: auroc(la_mine, i) - auroc(la_theirs, i),
    }
    out = {k: bootstrap_diff(fn, n_img) for k, fn in tests.items()}
    out["_meta"] = {"name": name, "namespace": TAG, "seeds": list(seeds), "against": other_tag,
                    "against_seeds": list(other_seeds), "n_images": n_img, "n_oracle_objects": int(len(y)),
                    "note": "sensitivity analysis; unadjusted; one-sided p for estimate > 0"}
    write_json(BASE / f"contrast_vs_{other_tag}.json", out)
    return out


def run_loto(bank: Bank, seeds, args) -> dict:
    """Leave-one-tumour-out oracle subtype generalisation with a LoRA-adapted encoder."""

    path = BASE / "loto.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    c = bank.cand
    ann_mit = ((c["source"] == "annotation") & (c["is_mitosis"] == 1)).to_numpy() & bank.has_local
    cfg = HeadConfig(fusion="local", loss="subtype_only")
    for tumor in bank.tumors:
        for seed in seeds:
            key = f"{tumor}__seed{seed}"
            if key in out:
                continue
            held = (c["tumor_type"] == tumor).to_numpy()
            tr = np.flatnonzero(ann_mit & ~held & (c["partition"] == "train").to_numpy())
            va = np.flatnonzero(ann_mit & ~held & (c["partition"] == "validation").to_numpy())
            te = np.flatnonzero(ann_mit & held)
            if args.limit_train:  # smoke tests only
                tr = np.random.default_rng(seed).choice(tr, size=min(args.limit_train, len(tr)), replace=False)
            model, info = train_model(bank, cfg, "subtype", tr, seed, {"subtype": va}, args,
                                      f"LOTO {tumor}/s{seed}")
            _, la_va = head_logits(model, bank, encode(model, c, va, args), va)
            tau = best_ba_threshold(bank.y_a[va].numpy(), sigmoid(la_va))
            _, la_te = head_logits(model, bank, encode(model, c, te, args), te)
            out[key] = oracle_subtype(bank.y_a[te].numpy(), sigmoid(la_te), tau)
            out[key]["epochs_best_val"] = info["best_val"]
            write_json(path, out)
            print(f"LOTO {tumor} seed {seed}: BA {out[key]['balanced_accuracy']:.4f} "
                  f"AUROC {out[key]['auroc']:.4f}", flush=True)
            del model
            torch.cuda.empty_cache()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--variants", default=",".join(PRIMARY))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--eval-batch", type=int, default=256)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--lora-scope", default="mlp", choices=sorted(LORA_SCOPES),
                        help="block components that receive LoRA adapters")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="recompute block activations (memory for very large encoders)")
    parser.add_argument("--lr-lora", type=float, default=1.5e-4)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--stage", default="variants", choices=["variants", "finalise", "loto", "compare"])
    parser.add_argument("--against", default=None,
                        help="compare stage: reference namespace (default: this backbone's MLP-scope family)")
    parser.add_argument("--against-seeds", default="0,1,2")
    parser.add_argument("--limit-train", type=int, default=0, help="smoke test: cap training rows")
    parser.add_argument("--soft-labels", action="store_true",
                        help="train the subtype head on the experts' vote fraction (evaluation keeps majority labels)")
    args = parser.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    configure(args.backbone, args.lora_scope, args.soft_labels)
    seeds = [int(s) for s in args.seeds.split(",")]
    bank = Bank(args.backbone)
    if args.soft_labels:
        bank.y_a_soft = torch.from_numpy(vote_fractions(
            bank.cand, pd.read_pickle(WORK_ROOT / "registry_objects.pkl"),
            pd.read_csv(REPO_ROOT / "data" / "raw" / "track2" / "MIDOG25_Atypical_Classification_Train_Set.csv")))
    if args.limit_train:
        original = bank.train_rows

        def capped(mining="ordinary", seed=0):
            rows = original(mining, seed)
            return np.random.default_rng(seed).choice(rows, size=min(args.limit_train, len(rows)), replace=False)

        bank.train_rows = capped
    ev = Evaluator(bank)
    if args.stage == "compare":
        other = args.against or f"lora_{args.backbone}"
        res = compare_namespaces(ev, args.variants, seeds, other,
                                 [int(s) for s in args.against_seeds.split(",")])
        print(json.dumps({k: v for k, v in res.items() if k != "_meta"}, indent=1), flush=True)
        return 0
    write_json(BASE / "config.json",
               {**vars(args), "crop_px": CROP_PX, "local_fov_um": LOCAL_FOV_UM,
                "train_rows_seed0": int(len(bank.train_rows("ordinary", 0)))})
    if args.stage == "loto":
        run_loto(bank, seeds, args)
        return 0
    specs = variant_specs()
    if args.stage == "variants":
        for seed in seeds:  # seed-major order: a complete first replicate arrives early
            for name in args.variants.split(","):
                fit_and_evaluate(bank, ev, name, specs[name], seed, args)
    results = summarise(seeds, list(specs))
    drop = {p: float(np.mean(results[n]["val_composite_seeds"]))
            for n, p in (("ctx_gate", 0.0), ("ctx_gate_drop25", 0.25), ("ctx_gate_drop50", 0.5))
            if n in results}
    if drop:
        final_p = max(drop, key=drop.get)
        final_name = {0.0: "ctx_gate", 0.25: "ctx_gate_drop25", 0.5: "ctx_gate_drop50"}[final_p]
        results["_final_model"] = {"name": final_name, "context_dropout": final_p,
                                   "validation_composite": drop}
        if all((RUN_DIR / f"{n}__seed{s}.json").exists() for n in PRIMARY for s in seeds):
            results["_statistics"] = statistics(seeds, final_name)
    write_json(BASE / "ablation_results.json", results)
    if args.stage == "finalise" and drop:
        finalise(bank, ev, results, seeds, args)
    return 0


def finalise(bank: Bank, ev: Evaluator, results: dict, seeds, args) -> None:
    """Calibration, selective review and export for the validation-selected final model,
    plus a seed ensemble (exploratory) of the same configuration."""

    final_name = results["_final_model"]["name"]
    spec = variant_specs()[final_name]
    seed = seeds[0]
    model = Adapted(args.backbone, spec["cfg"], args.rank, args.alpha, args.lora_scope,
                    args.grad_checkpoint).cuda()
    model.load(torch.load(MODEL_ROOT / f"{TAG}_{final_name}_seed{seed}.pt"))
    rows = needed_rows(bank, ev)
    pos = {int(r): i for i, r in enumerate(rows)}
    predictor = LoRAPredictor(bank, model, encode(model, bank.cand, rows, args), pos)
    th = {k: results[final_name]["thresholds"][k]["mean"] for k in ("tau_m", "tau_a")}
    cal = calibration_and_review(bank, ev, predictor, th)
    export_predictions(bank, ev, predictor, th, cal)
    # Seed ensemble: average logits of every seed of the final configuration.
    logits = [np.load(LOGIT_DIR / f"{final_name}__seed{s}.npz") for s in seeds
              if (LOGIT_DIR / f"{final_name}__seed{s}.npz").exists()]
    ens_rows = logits[0]["rows"]
    lm = np.mean([z["logit_m"] for z in logits], 0)
    la = np.mean([z["logit_a"] for z in logits], 0)
    lookup = {int(r): i for i, r in enumerate(ens_rows)}

    class Fixed:
        def __call__(self, bank, idx, context_override=None):
            sel = [lookup[int(i)] for i in idx]
            return lm[sel], la[sel]

    ens, _ = ev.run(Fixed())
    out = {"final_model": final_name, "calibration_review_seed0": cal, "seed_ensemble": ens,
           "ensemble_seeds": len(logits)}
    write_json(BASE / "final.json", out)
    print(json.dumps({"ensemble_test": ens["test"], "ensemble_oracle": ens["oracle_subtype_test"]},
                     default=str)[:1500], flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

