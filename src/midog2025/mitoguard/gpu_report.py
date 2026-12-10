"""Tables and figures for the GPU-scale run, with the laptop-scale run as the reference.

Reads JSON written by gpu_detector / gpu_probe / gpu_lora (``MITOGUARD_OUT``) and the
committed laptop results (``reports/generated/mitoguard``); writes ``results_tables.md``
and ``figures/*.png`` into ``MITOGUARD_OUT``. Sections whose inputs are missing are skipped.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..paths import REPORT_ROOT
from .common import OUT_ROOT, WORK_ROOT, physical_crop

LAPTOP = REPORT_ROOT / "mitoguard"
FIG = OUT_ROOT / "figures"
LORA_BACKBONE = os.getenv("MITOGUARD_LORA_BACKBONE", "phikon_v2")
LORA = OUT_ROOT / "experiments" / f"lora_{LORA_BACKBONE}"
# Reference categorical palette (fixed order) and text inks.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TUMOR_SHORT = {
    "canine cutaneous mast cell tumor": "Canine MCT", "canine lung cancer": "Canine lung",
    "canine lymphosarcoma": "Canine lymphoma", "canine soft tissue sarcoma": "Canine STS",
    "human breast cancer": "Human breast", "human melanoma": "Human melanoma",
    "human neuroendocrine tumor": "Human NET",
}
VARIANT_LABEL = {
    "cascade_local": "A1 cascade", "joint_hier_local": "A2 joint hierarchy", "flat3_local": "A3 flat 3-class",
    "ctx_gate": "A5 residual gate", "ctx_gate_drop25": "A6 gate + drop 0.25",
    "ctx_gate_drop50": "A6 gate + drop 0.5", "joint_wide_local": "A12 joint, wide head",
}


def _style() -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.dpi": 110, "savefig.dpi": 170, "savefig.bbox": "tight",
    })


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def ms(d, key="mean", digits=3):
    if d is None:
        return "–"
    if isinstance(d, dict):
        if "sd" in d and d.get("sd"):
            return f"{d['mean']:.{digits}f} ± {d['sd']:.{digits}f}"
        return f"{d.get(key, float('nan')):.{digits}f}"
    return f"{d:.{digits}f}"


def mean(d):
    return d["mean"] if isinstance(d, dict) else d


def n_seeds(v: dict) -> int:
    return int(v.get("seeds") or len(v.get("per_seed_test") or [None]))


def _bars(ax, labels, series: list[tuple[str, list, str]], fmt="{:.2f}", label_last=True):
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(labels))
    for k, (name, values, color) in enumerate(series):
        vals = np.array([np.nan if v is None else v for v in values], float)
        bars = ax.bar(x + (k - (n - 1) / 2) * width, vals, width * 0.92, color=color, label=name,
                      edgecolor="white", linewidth=1.0)
        if label_last and k == n - 1:
            for b, v in zip(bars, vals, strict=True):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, fmt.format(v), ha="center",
                            va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, [lab.replace(" ", "\n", 1) for lab in labels], rotation=0)
    return ax


# --------------------------------------------------------------------------- detector
def detector_section(lines: list[str]) -> None:
    gpu, lap = load(OUT_ROOT / "gateB_detector_metrics.json"), load(LAPTOP / "gateB_detector_metrics.json")
    if gpu is None:
        return
    lines += ["## Gate B: proposal detector (A0)", ""]
    lines += ["| Run | Partition | Threshold | F1 | Precision | Recall | Recall @ proposal floor | Floor |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for tag, res in (("Laptop (ResNet18, 0.5 µm/px, CPU)", lap), ("GPU (ConvNeXt-S FPN, 0.25 µm/px, 5-fold)", gpu)):
        if res is None:
            continue
        for part in ("validation", "test"):
            r = res["by_partition"][part]["at_f1_threshold"]
            f = res["by_partition"][part]["at_proposal_threshold"]
            lines.append(f"| {tag} | {part} | {r['threshold']:.2f} | {r['f1']:.3f} | {r['precision']:.3f} | "
                         f"{r['recall']:.3f} | {f['recall']:.3f} | {res['proposal_threshold']:.2f} |")
    lines.append("")
    tumors = sorted(gpu["test_by_tumor"])
    lines += ["| Tumour (test) | GT mitoses | Laptop F1 | GPU F1 | GPU precision | GPU recall |",
              "|---|---:|---:|---:|---:|---:|"]
    for t in tumors:
        g = gpu["test_by_tumor"][t]
        lf = lap["test_by_tumor"][t]["f1"] if lap else None
        lines.append(f"| {t} | {g['tp'] + g['fn']} | {ms(lf)} | {g['f1']:.3f} | {g['precision']:.3f} | {g['recall']:.3f} |")
    lines.append("")
    if "nms_selection_validation" in gpu:
        options = ", ".join("{} µm → F1 {:.3f}".format(k, v["f1"])
                            for k, v in gpu["nms_selection_validation"].items())
        lines.append(f"Point-NMS radius selected on validation: {gpu['nms_radius_um']} µm ({options}).")
        lines.append("")
    # Figure: per-tumour F1, laptop vs GPU.
    fig, ax = plt.subplots(figsize=(9, 3.6))
    series = []
    if lap:
        series.append(("Laptop run", [lap["test_by_tumor"][t]["f1"] for t in tumors], BLUE))
    series.append(("GPU run", [gpu["test_by_tumor"][t]["f1"] for t in tumors], ORANGE))
    _bars(ax, [TUMOR_SHORT.get(t, t) for t in tumors], series)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Detection F1 (test)")
    ax.set_title("Detector F1 by tumour type on the 76 test ROIs")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(FIG / "detector_f1_by_tumor.png")
    plt.close(fig)
    # Figure: validation sweep.
    sweep = pd.DataFrame(gpu["validation_sweep"])
    sweep = sweep[(sweep["tp"] + sweep["fp"]) > 0]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for col, color, name in (("precision", BLUE, "Precision"), ("recall", ORANGE, "Recall"), ("f1", AQUA, "F1")):
        ax.plot(sweep["threshold"], sweep[col], color=color, lw=2, label=name)
    ax.axvline(gpu["f1_threshold"], color=INK2, lw=1, ls="--", label="F1-optimal threshold")
    ax.axvline(gpu["proposal_threshold"], color=INK2, lw=1, ls=":", label="Proposal floor (recall ≥ 0.95)")
    ax.set_xlabel("Heatmap score threshold")
    ax.set_ylim(0, 1)
    ax.set_title("GPU detector on validation ROIs (out-of-fold)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(FIG / "detector_validation_sweep.png")
    plt.close(fig)


# --------------------------------------------------------------------------- probe
def probe_section(lines: list[str]) -> None:
    probe = load(OUT_ROOT / "experiments" / "gpu_backbone_probe.json")
    if probe is None:
        return
    names = [k for k in probe if not k.startswith("_")]
    names.sort(key=lambda k: -probe[k]["validation_composite"])
    lines += ["## A10 at scale: frozen-encoder linear probes (224 px, 32 µm local crops)", "",
              "| Encoder | Dim | Verification AUROC val / test | Verification AP test | Subtype AUROC val / test | Subtype BA test |",
              "|---|---:|---|---:|---|---:|"]
    for k in names:
        r = probe[k]
        lines.append(f"| `{k}` | {r['embedding_dim']} | {r['verification']['validation']['auroc']:.3f} / "
                     f"{r['verification']['test']['auroc']:.3f} | {r['verification']['test']['ap']:.3f} | "
                     f"{r['subtype']['validation']['auroc']:.3f} / {r['subtype']['test']['auroc']:.3f} | "
                     f"{r['subtype']['test']['balanced_accuracy']:.3f} |")
    lines += ["", f"Selection rule: {probe['_selection']['rule']}; ranking: "
              + ", ".join(f"`{n}`" for n in probe["_selection"]["ranking"]) + ".", ""]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, task, title in ((axes[0], "verification", "Mitosis vs imposter"), (axes[1], "subtype", "Atypical vs normal")):
        vals = [probe[k][task]["test"]["auroc"] for k in names]
        y = np.arange(len(names))
        ax.barh(y, vals, color=BLUE, height=0.6)
        for yy, v in zip(y, vals, strict=True):
            ax.text(v + 0.005, yy, f"{v:.3f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(y, names)
        if task == "verification":  # shared y-axis: invert once so the best encoder is on top
            ax.invert_yaxis()
        ax.set_xlim(0.5, 1.0)
        ax.set_xlabel("Test AUROC (linear probe, frozen)")
        ax.set_title(title)
    fig.savefig(FIG / "encoder_probe_auroc.png")
    plt.close(fig)


# --------------------------------------------------------------------------- LoRA ablations
def lora_section(lines: list[str]) -> dict | None:
    res = load(LORA / "ablation_results.json")
    lap = load(LAPTOP / "experiments" / "ablation_results.json")
    if not res:
        return None
    variants = [v for v in VARIANT_LABEL if v in res]
    cfg = load(LORA / "config.json") or {}
    lines += [f"## Gates C–F with an adapted encoder (LoRA, `{cfg.get('backbone', '?')}`), end to end on detector proposals", "",
              "Mean ± SD over seeds on the 76 test ROIs. Thresholds from validation; FP @ matched recall uses the "
              "largest τ_M with validation recall ≥ 0.80 (preregistered).", "",
              "| Variant | Seeds | Det F1 | Joint AMF F1 | AMF P | AMF R | Oracle subtype BA | Oracle AUROC | Verification AUROC (oracle) | FP @ matched recall | Laptop AMF F1 |",
              "|---|---:|---|---|---:|---:|---|---|---:|---:|---:|"]
    for v in variants:
        r = res[v]
        t = r["test"]
        lap_amf = ms(lap[v]["test"]["amf_f1"]) if lap and v in lap else "–"
        lines.append(f"| {VARIANT_LABEL[v]} | {r.get('seeds', '?')} | {ms(t['det_f1'])} | {ms(t['amf_f1'])} | "
                     f"{mean(t['amf_precision']):.3f} | {mean(t['amf_recall']):.3f} | "
                     f"{ms(r['oracle_subtype_test']['balanced_accuracy'])} | {ms(r['oracle_subtype_test']['auroc'])} | "
                     f"{mean(r['oracle_verification_test']['auroc']):.3f} | {mean(r['test_matched_recall']['fp_total']):.0f} | {lap_amf} |")
    lines.append("")
    stats = res.get("_statistics")
    if stats:
        lines += ["### Primary hypotheses (specimen-level paired bootstrap, 2,000 resamples, Holm)", "",
                  "| Contrast | Estimate | 95% CI | one-sided p | Holm p |", "|---|---:|---|---:|---:|"]
        for k, s in stats["primary"].items():
            lines.append(f"| {k} | {s['estimate']:+.4f} | [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] | "
                         f"{s['p_one_sided']:.3f} | {s['p_holm']:.3f} |")
        for k, s in stats["secondary_unadjusted"].items():
            lines.append(f"| {k} (secondary) | {s['estimate']:+.4f} | [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] | "
                         f"{s['p_one_sided']:.3f} | – |")
        lines.append("")
    if "_final_model" in res:
        fm = res["_final_model"]
        lines += [f"Final model (validation rule): `{fm['name']}` (context dropout {fm['context_dropout']}); "
                  f"validation composites {json.dumps(fm['validation_composite'])}.", ""]
        r = res[fm["name"]]
        lines += ["### Final model by tumour (test)", "",
                  "| Tumour | Det F1 | Joint AMF F1 | Oracle subtype BA | GT mitoses | GT AMF |", "|---|---|---|---|---:|---:|"]
        for t, d in r["test_by_tumor"].items():
            ob = r["oracle_subtype_by_tumor"].get(t, {})
            lines.append(f"| {t} | {ms(d['det_f1'])} | {ms(d['amf_f1'])} | {ms(ob.get('balanced_accuracy'))} | "
                         f"{mean(d['gt_mitoses']):.0f} | {mean(d['gt_amf']):.0f} |")
        lines.append("")
    swaps = {v: res[v]["context_swap_seed0"] for v in variants if "context_swap_seed0" in res[v]}
    if swaps:
        lines += ["### Context-swap diagnostic (seed 0, test annotations)", "",
                  "| Model | Mean ΔpM, mitoses given background context | Mitoses flipped to reject | Imposters flipped to accept |",
                  "|---|---:|---:|---:|"]
        for v, s in swaps.items():
            b = s["background_context"]
            lines.append(f"| {VARIANT_LABEL[v]} | {b['mitoses_mean_delta_pM']:+.3f} | {b['mitoses_flipped_to_reject']:.1%} | "
                         f"{b['imposters_flipped_to_accept']:.1%} |")
        lines.append("")
    # Figure: laptop frozen ViT-S vs GPU LoRA per variant.
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    short = {"ctx_gate_drop25": "A6 (0.25)", "ctx_gate_drop50": "A6 (0.5)"}
    labels = [short.get(v, VARIANT_LABEL[v].split(" ", 1)[0]) for v in variants]
    for ax, key, title in ((axes[0], "det_f1", "Detection F1"), (axes[1], "amf_f1", "Joint atypical-mitosis F1")):
        series = []
        if lap:
            series.append(("Laptop: frozen ViT-S", [mean(lap[v]["test"][key]) if v in lap else None for v in variants], BLUE))
        series.append(("GPU: LoRA large encoder", [mean(res[v]["test"][key]) for v in variants], ORANGE))
        _bars(ax, labels, series)
        ax.set_ylim(0, 1)
        ax.set_title(f"{title} (test, mean over seeds)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(FIG / "ablation_laptop_vs_gpu.png")
    plt.close(fig)
    return res


# --------------------------------------------------------------------------- scale vs adaptation
def scaling_section(lines: list[str]) -> None:
    """Same pipeline and test set; only the encoder, and whether/where it is adapted, change."""

    exp = OUT_ROOT / "experiments"
    systems = [("Laptop: DINOv3 ViT-S/16, frozen", LAPTOP / "experiments" / "ablation_results.json"),
               ("Midnight ViT-g/14 (pathology), frozen", OUT_ROOT / "frozen_midnight" / "experiments" / "ablation_results.json"),
               ("Phikon-v2 ViT-L/16 (pathology), frozen", OUT_ROOT / "frozen_phikon_v2" / "experiments" / "ablation_results.json"),
               ("Phikon-v2 ViT-L/16, LoRA on MLP (primary)", LORA / "ablation_results.json"),
               ("Phikon-v2 ViT-L/16, LoRA on attention + MLP", exp / f"lora_{LORA_BACKBONE}_all" / "ablation_results.json"),
               ("Midnight ViT-g/14, LoRA on MLP", exp / "lora_midnight" / "ablation_results.json"),
               ("Midnight ViT-g/14, LoRA on attention + MLP", exp / "lora_midnight_all" / "ablation_results.json"),
               ("DINOv3 ViT-H+/16 (natural images), LoRA on attention + MLP",
                exp / "lora_dinov3_vith16plus_all" / "ablation_results.json"),
               ("DINOv3 ViT-H+/16, LoRA on attention + MLP, trained on expert vote fractions",
                exp / "lora_dinov3_vith16plus_all_soft" / "ablation_results.json")]
    final = "ctx_gate_drop50"  # validation-selected final configuration of the primary LoRA family
    rows = []
    for label, path in systems:
        r = load(path)
        for variant in ("cascade_local", final):
            if r and variant in r:
                rows.append((label, variant, r[variant]))
    if not rows:
        return
    lines += ["## Encoder scale versus encoder adaptation", "",
              "Same detector proposals (except the laptop row, which uses the laptop detector), split, evaluator "
              "and threshold rules; only the encoder and whether (and where) it is adapted change. Follow-up runs "
              f"train only the final configuration (`{final}`).", "",
              "Joint AMF AP and oracle subtype PR-AUC are threshold-free.", "",
              "| Encoder | Variant | Seeds | Det F1 | Joint AMF F1 | Joint AMF AP | Oracle subtype BA | Oracle subtype AUROC | "
              "Oracle subtype PR-AUC | Verification AUROC (oracle) |",
              "|---|---|---:|---|---|---|---|---|---|---:|"]
    for label, variant, v in rows:
        lines.append(f"| {label} | {VARIANT_LABEL.get(variant, variant)} | {n_seeds(v)} | {ms(v['test']['det_f1'])} | "
                     f"{ms(v['test']['amf_f1'])} | {ms(v.get('test_joint_amf_ap'))} | "
                     f"{ms(v['oracle_subtype_test']['balanced_accuracy'])} | {ms(v['oracle_subtype_test']['auroc'])} | "
                     f"{ms(v['oracle_subtype_test'].get('pr_auc'))} | {mean(v['oracle_verification_test']['auroc']):.3f} |")
    lines.append("")
    contrasts = [("Phikon-v2: LoRA on attention + MLP vs MLP only",
                  exp / f"lora_{LORA_BACKBONE}_all" / f"contrast_vs_lora_{LORA_BACKBONE}.json"),
                 ("MLP LoRA: Midnight ViT-g/14 vs Phikon-v2 ViT-L/16",
                  exp / "lora_midnight" / f"contrast_vs_lora_{LORA_BACKBONE}.json"),
                 ("Midnight ViT-g/14 (MLP LoRA) vs Phikon-v2 ViT-L/16 (attention + MLP LoRA)",
                  exp / "lora_midnight" / f"contrast_vs_lora_{LORA_BACKBONE}_all.json"),
                 ("Midnight ViT-g/14: LoRA on attention + MLP vs MLP only",
                  exp / "lora_midnight_all" / "contrast_vs_lora_midnight.json"),
                 ("Attention + MLP LoRA: Midnight ViT-g/14 vs Phikon-v2 ViT-L/16",
                  exp / "lora_midnight_all" / f"contrast_vs_lora_{LORA_BACKBONE}_all.json"),
                 ("Attention + MLP LoRA: DINOv3 ViT-H+/16 vs Phikon-v2 ViT-L/16",
                  exp / "lora_dinov3_vith16plus_all" / f"contrast_vs_lora_{LORA_BACKBONE}_all.json"),
                 ("DINOv3 ViT-H+/16 (attention + MLP LoRA) vs Midnight ViT-g/14 (MLP LoRA)",
                  exp / "lora_dinov3_vith16plus_all" / "contrast_vs_lora_midnight.json"),
                 ("DINOv3 ViT-H+/16 vs Midnight ViT-g/14 (both attention + MLP LoRA)",
                  exp / "lora_dinov3_vith16plus_all" / "contrast_vs_lora_midnight_all.json"),
                 ("DINOv3 ViT-H+/16: trained on expert vote fractions vs majority labels",
                  exp / "lora_dinov3_vith16plus_all_soft" / "contrast_vs_lora_dinov3_vith16plus_all.json")]
    found = [(label, load(path)) for label, path in contrasts if load(path)]
    if found:
        def cell(d: dict, digits: int = 3) -> str:
            p = d["p_one_sided"]
            p_txt = "< 0.0005" if p == 0 else (f"{p:.4f}".rstrip("0") if p < 0.01 else f"{p:.3f}")
            return (f"{d['estimate']:+.{digits}f} [{d['ci95'][0]:+.{digits}f}, {d['ci95'][1]:+.{digits}f}], "
                    f"p {p_txt}")

        lines += [f"### Paired contrasts of the final configuration (`{final}`)", "",
                  "Specimen-level paired bootstrap over the 76 test ROIs (2,000 resamples; seeds averaged within "
                  "each resample). Sensitivity analyses, not preregistered: unadjusted, one-sided p for a "
                  "difference > 0.", "",
                  "| Contrast | Seeds | Δ Joint AMF F1 | Δ Det F1 | Δ Oracle subtype BA | Δ Oracle subtype AUROC | FPs removed @ matched recall |",
                  "|---|---|---|---|---|---|---|"]
        for label, c in found:
            m = c["_meta"]
            lines.append(f"| {label} | {len(m['seeds'])} vs {len(m['against_seeds'])} | {cell(c['joint_amf_f1'])} | "
                         f"{cell(c['detection_f1'])} | {cell(c['oracle_subtype_ba'])} | {cell(c['oracle_subtype_auroc'])} | "
                         f"{cell(c['fp_at_matched_recall_reduction'], 1)} |")
        lines.append("")
    sel = [(label, v) for label, variant, v in rows if variant == final]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(sel) + 1.6))
    names = [label.replace("Laptop: ", "").replace(" (pathology)", "").replace(" (primary)", "")
             .replace(", ", " ") + ("" if n_seeds(v) > 1 else " (1 seed)") for label, v in sel]
    for ax, (key, getter, title) in zip(axes, (
            ("amf", lambda v: mean(v["test"]["amf_f1"]), "Joint atypical-mitosis F1 (test)"),
            ("ba", lambda v: mean(v["oracle_subtype_test"]["balanced_accuracy"]), "Oracle subtype balanced accuracy (test)")), strict=True):
        vals = [getter(v) for _, v in sel]
        colors = [ORANGE if "LoRA" in label else BLUE for label, _ in sel]
        y = np.arange(len(vals))
        ax.barh(y, vals, color=colors, height=0.6)
        for yy, val in zip(y, vals, strict=True):
            ax.text(val + 0.01, yy, f"{val:.3f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(y, names if key == "amf" else [""] * len(names))
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(title)
    from matplotlib.patches import Patch

    axes[1].legend(handles=[Patch(color=BLUE, label="Frozen encoder"), Patch(color=ORANGE, label="LoRA-adapted encoder")],
                   loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Final model (context gate, dropout 0.5): what changes when the encoder is scaled vs adapted",
                 fontsize=10, x=0.02, ha="left")
    fig.savefig(FIG / "scale_vs_adaptation.png")
    plt.close(fig)


# --------------------------------------------------------------------------- best model
ENSEMBLE_LABEL = {
    "midnight_mlp_x3": "Midnight MLP-LoRA ×3", "midnight_all_x3": "Midnight att+MLP-LoRA ×3",
    "midnight_x6": "Midnight MLP + att+MLP ×6", "midnight_mlp+phikon_all_x6": "Midnight MLP ×3 + Phikon-v2 att+MLP ×3",
    "adapted_final_all": "Phikon-v2 ×6 + Midnight ×6", "best_per_encoder_x6": "Midnight att+MLP ×3 + Phikon-v2 att+MLP ×3",
    "dinov3h_x3": "DINOv3-H+ ×3", "dinov3h_tta_x3": "DINOv3-H+ ×3, TTA", "phikon_all_tta_x3": "Phikon-v2 att+MLP ×3, TTA",
    "dinov3h+midnight_mlp_x6": "DINOv3-H+ ×3 + Midnight MLP ×3", "dinov3h+midnight_all_x6": "DINOv3-H+ ×3 + Midnight att+MLP ×3",
    "dinov3h+phikon_all_x6": "DINOv3-H+ ×3 + Phikon-v2 att+MLP ×3",
    "three_encoders_x9": "DINOv3-H+ + Midnight att+MLP + Phikon-v2 att+MLP ×9",
    "three_encoders_mlp_midnight_x9": "DINOv3-H+ + Midnight MLP + Phikon-v2 att+MLP ×9",
    "all_adapted_x15": "All adapted final-configuration models ×15",
    "three_encoders_tta_x9": "DINOv3-H+ + Midnight att+MLP + Phikon-v2 att+MLP ×9, TTA",
    "dinov3h_soft_x3": "DINOv3-H+ vote-trained ×3", "dinov3h_soft_tta_x3": "DINOv3-H+ vote-trained ×3, TTA",
    "dinov3h_hard+soft_tta_x6": "DINOv3-H+ majority- + vote-trained ×6, TTA",
    "three_encoders_soft_tta_x9": "DINOv3-H+ vote-trained + Midnight att+MLP + Phikon-v2 att+MLP ×9, TTA",
}


def best_model_section(lines: list[str]) -> None:
    """Declared logit ensembles (validation-selected) and agreement with the individual experts."""

    exp = OUT_ROOT / "experiments"
    ens = load(exp / "ensembles" / "ensemble_results.json")
    if ens:
        sel = ens["_selection"]["selected"]
        lines += ["## Best-model campaign: declared ensembles", "",
                  "Mean of member logits, scored by the unchanged evaluator (validation-only threshold rules). "
                  f"Selection rule: {ens['_selection']['rule']}. Every declared ensemble is listed; the selected "
                  "one is in bold. Round-2 ensembles were declared after the DINOv3-H+ single models were scored; "
                  "round-3 ensembles (vote-trained members) after two vote-trained single models were scored.", "",
                  "| Ensemble | Validation objective | Det F1 | Joint AMF F1 | Joint AMF AP | Oracle subtype BA | "
                  "Oracle subtype AUROC | Oracle subtype PR-AUC | Verification AUROC (oracle) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        order = sorted((k for k in ens if not k.startswith("_")), key=lambda k: -ens[k]["validation"]["objective"])
        for k in order:
            v = ens[k]
            name = ENSEMBLE_LABEL.get(k, k)
            name = f"**{name}**" if k == sel else name
            t, o = v["test"], v["oracle_subtype_test"]
            lines.append(f"| {name} | {v['validation']['objective']:.4f} | {t['det_f1']:.3f} | {t['amf_f1']:.3f} | "
                         f"{v['test_joint_amf_ap']:.3f} | {o['balanced_accuracy']:.3f} | {o['auroc']:.3f} | "
                         f"{o['pr_auc']:.3f} | {v['oracle_verification_test']['auroc']:.3f} |")
        ci = ens[sel]["ci95_specimen_bootstrap"]
        lines += ["", "Selected ensemble, specimen-level 95% CIs (2,000 resamples): "
                  + "; ".join(f"{k.replace('_', ' ')} [{a:.3f}, {b:.3f}]" for k, (a, b) in ci.items()) + ".", ""]
        for ref in ("midnight_mlp", "dinov3h_all"):
            c = ens[sel].get(f"paired_vs_{ref}")
            if c:
                lines.append(f"Selected ensemble minus the seed-averaged `{ref}` single models: "
                             + "; ".join(f"{k.replace('_', ' ')} {d['estimate']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
                                         for k, d in c.items() if k != "_meta") + ".")
        lines.append("")
    hc = load(exp / "human_ceiling.json")
    if hc:
        e = hc["expert1_vs_expert2"]["ref_expert1"]
        lines += ["## Atypia: model versus the individual experts (test mitoses)", "",
                  f"{hc['n']} test mitoses ({hc['n_atypical']} atypical by majority). Expert 1 and expert 2 label every "
                  f"figure; expert 3 labels {hc['expert3_labelled']}. All raters agree on "
                  f"{hc['unanimous_fraction']:.1%}.", "",
                  "| Rater or model | κ vs expert 1 | κ vs expert 2 | κ vs majority | BA vs majority | AUROC vs majority | "
                  "AUROC, unanimous figures | BA, unanimous figures |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|",
                  f"| Expert 1 | – | {e['kappa']:.3f} | {hc['experts_vs_majority']['expert1']['kappa']:.3f} | "
                  f"{hc['experts_vs_majority']['expert1']['balanced_accuracy']:.3f} | – | – | – |",
                  f"| Expert 2 | {e['kappa']:.3f} | – | {hc['experts_vs_majority']['expert2']['kappa']:.3f} | "
                  f"{hc['experts_vs_majority']['expert2']['balanced_accuracy']:.3f} | – | – | – |"]
        for k, v in hc["models"].items():
            lines.append(f"| `{k}` | {v['vs_expert1']['kappa']:.3f} | {v['vs_expert2']['kappa']:.3f} | "
                         f"{v['vs_majority']['kappa']:.3f} | {v['vs_majority']['balanced_accuracy']:.3f} | "
                         f"{v['auroc_vs_majority']:.3f} | {v['auroc_unanimous_only']:.3f} | {v['ba_unanimous_only']:.3f} |")
        lines += ["", "Experts' agreement with the majority is optimistic: their own vote is part of it.", ""]
        best = list(hc["models"])[-1]
        v = hc["models"][best]
        fig, ax = plt.subplots(figsize=(7.5, 2.6))
        labels = ["Expert 1 vs expert 2", "Model vs expert 1", "Model vs expert 2"]
        vals = [e["kappa"], v["vs_expert1"]["kappa"], v["vs_expert2"]["kappa"]]
        y = np.arange(3)
        ax.barh(y, vals, color=[BLUE, ORANGE, ORANGE], height=0.55)
        for yy, val in zip(y, vals, strict=True):
            ax.text(val + 0.01, yy, f"κ = {val:.2f}", va="center", fontsize=9, color=INK)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(f"Atypical vs normal on {hc['n']} test mitoses: the selected model agrees with each pathologist "
                     "as well as they agree with each other", fontsize=9, loc="left")
        fig.savefig(FIG / "model_vs_experts_kappa.png")
        plt.close(fig)


# --------------------------------------------------------------------------- LOTO
def loto_section(lines: list[str], lora: dict | None) -> None:
    loto = load(LORA / "loto.json")
    lap = load(LAPTOP / "experiments" / "loto_backbone_results.json")
    if not loto:
        return
    rows = {}
    for key, r in loto.items():
        tumor, _ = key.split("__seed")
        rows.setdefault(tumor, []).append(r)
    tumors = sorted(rows)
    lap_folds = lap["_loto_dinov3"]["erm_wce"]["folds"] if lap else {}
    in_domain = (lora or {}).get(((lora or {}).get("_final_model") or {}).get("name", ""), {}).get("oracle_subtype_by_tumor", {})
    lines += ["## Leave-one-tumour-out subtype generalisation (oracle crops)", "",
              "| Held-out tumour | Seeds | GPU LoRA BA | GPU LoRA AUROC | Laptop frozen BA | In-domain BA (final model, test) |",
              "|---|---:|---:|---:|---:|---:|"]
    ba, auc = [], []
    for t in tumors:
        b = float(np.mean([r["balanced_accuracy"] for r in rows[t]]))
        a = float(np.mean([r["auroc"] for r in rows[t]]))
        ba.append(b)
        auc.append(a)
        lf = lap_folds.get(t, {}).get("balanced_accuracy")
        idb = in_domain.get(t, {}).get("balanced_accuracy")
        lines.append(f"| {t} | {len(rows[t])} | {b:.3f} | {a:.3f} | {ms(lf)} | {ms(idb)} |")
    lines += [f"| **Mean** | | **{np.mean(ba):.3f}** | **{np.mean(auc):.3f}** | "
              f"{lap['_loto_dinov3']['erm_wce']['mean_ba']:.3f} | |" if lap else f"| **Mean** | | **{np.mean(ba):.3f}** | **{np.mean(auc):.3f}** | – | |", ""]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    series = []
    if lap:
        series.append(("Laptop: frozen ViT-S", [mean(lap_folds[t]["balanced_accuracy"]) if t in lap_folds else None for t in tumors], BLUE))
    series.append(("GPU: LoRA-adapted Phikon-v2", ba, ORANGE))
    _bars(ax, [TUMOR_SHORT.get(t, t) for t in tumors], series)
    ax.axhline(0.5, color=INK2, lw=1, ls=":", label="Chance (0.5)")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Balanced accuracy on held-out tumour")
    ax.set_title("Leave-one-tumour-out atypical-vs-normal classification")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(FIG / "loto_subtype_ba.png")
    plt.close(fig)


# --------------------------------------------------------------------------- calibration
def calibration_section(lines: list[str]) -> None:
    final = load(LORA / "final.json")
    if not final:
        return
    cal = final["calibration_review_seed0"]
    lines += ["## Calibration and selective review (final model, seed 0)", "",
              "| Test | Verification ECE | Verification Brier | Subtype ECE | Subtype Brier |", "|---|---:|---:|---:|---:|"]
    for tag in ("uncalibrated", "temperature_scaled"):
        c = cal[tag]
        lines.append(f"| {tag.replace('_', ' ')} | {c['verification_ece']:.3f} | {c['verification_brier']:.3f} | "
                     f"{c['subtype_ece']:.3f} | {c['subtype_brier']:.3f} |")
    lines += ["", f"Temperatures (calibration partition): T_M = {cal['temperature_m']:.2f}, T_A = {cal['temperature_a']:.2f}.", "",
              "| Uncertainty band δ | Auto-decided | 3-class error (auto) | Referrals / mm² | AMF recall among auto |",
              "|---:|---:|---:|---:|---:|"]
    for r in cal["risk_coverage"]:
        lines.append(f"| {r['delta']} | {r['coverage']:.1%} | {r['selective_risk_3class']:.1%} | "
                     f"{r['review_referrals_per_mm2']:.1f} | {r['amf_recall_after_abstention']:.3f} |")
    ens = final.get("seed_ensemble")
    if ens:
        lines += ["", f"**Seed ensemble of the final configuration ({final['ensemble_seeds']} seeds, exploratory):** "
                  f"detection F1 {ens['test']['det_f1']:.3f}, joint AMF F1 {ens['test']['amf_f1']:.3f}, "
                  f"oracle subtype BA {ens['oracle_subtype_test']['balanced_accuracy']:.3f}, "
                  f"AUROC {ens['oracle_subtype_test']['auroc']:.3f}.", ""]
    rc = pd.DataFrame(cal["risk_coverage"])
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(rc["coverage"], rc["selective_risk_3class"], color=BLUE, lw=2, marker="o", ms=5, label="3-class error")
    ax.set_xlabel("Coverage (fraction decided automatically)")
    ax.set_ylabel("Error among auto-decided")
    ax.set_title("Risk–coverage, test proposals")
    ax.invert_xaxis()
    fig.savefig(FIG / "risk_coverage.png")
    plt.close(fig)


# --------------------------------------------------------------------------- gallery
def gallery(n: int = 6) -> None:
    path = OUT_ROOT / "final_test_predictions.csv"
    if not path.exists():
        return
    from .common import load_registry

    _, images = load_registry()
    mpp = images.set_index("file_name")["mpp"]
    pred = pd.read_csv(path)
    groups = [
        ("Atypical, correctly called", (pred["ground_truth"] == "atypical") & (pred["predicted_class"] == "atypical")),
        ("Normal, correctly called", (pred["ground_truth"] == "normal") & (pred["predicted_class"] == "normal")),
        ("Atypical called normal", (pred["ground_truth"] == "atypical") & (pred["predicted_class"] == "normal")),
        ("Mimic rejected", (pred["ground_truth"] == "background") & (pred["predicted_class"] == "background")
         & (pred["proposal_probability"] > 0.5)),
        ("False positive", (pred["ground_truth"] == "background") & (pred["predicted_class"] != "background")),
    ]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(groups), n, figsize=(1.7 * n, 1.9 * len(groups)))
    for r, (title, mask) in enumerate(groups):
        sub = pred[mask]
        picks = sub.iloc[rng.choice(len(sub), size=min(n, len(sub)), replace=False)] if len(sub) else sub
        for c in range(n):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(picks):
                o = picks.iloc[c]
                ax.imshow(physical_crop(o["image_id"], o["x"], o["y"], 48.0, float(mpp[o["image_id"]]), 160))
                ax.set_title(f"pM {o['verification_probability']:.2f} pA {o['atypical_probability'] / max(o['verification_probability'], 1e-6):.2f}",
                             fontsize=7, color=INK2, loc="center")
        axes[r, 0].text(-12, 80, title, fontsize=8, ha="right", va="center", color=INK)
    fig.savefig(FIG / "prediction_gallery.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    _style()
    FIG.mkdir(parents=True, exist_ok=True)
    lines = ["# MitoGuard GPU-scale results tables", "",
             "Generated by `python -m midog2025.mitoguard.gpu_report`. Laptop-scale numbers are read from "
             "`reports/generated/mitoguard/` (same split, evaluator and threshold rules).", ""]
    detector_section(lines)
    probe_section(lines)
    lora = lora_section(lines)
    scaling_section(lines)
    best_model_section(lines)
    loto_section(lines, lora)
    calibration_section(lines)
    gallery()
    (OUT_ROOT / "results_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT_ROOT / 'results_tables.md'} and {len(list(FIG.glob('*.png')))} figures")
    _ = WORK_ROOT
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
