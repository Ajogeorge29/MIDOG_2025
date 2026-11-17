"""Report figures (matplotlib, validated reference palette, light surface)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import OUT_ROOT

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FIG = OUT_ROOT / "figures"


def _style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def detector_sweep() -> None:
    det = json.loads((OUT_ROOT / "gateB_detector_metrics.json").read_text())
    s = [r for r in det["validation_sweep"] if r["tp"] + r["fp"] > 0]
    t = [r["threshold"] for r in s]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    _style(ax, "Proposal detector on validation specimens", "heatmap score threshold", "value")
    ax.grid(axis="y", color=GRID, lw=0.8)
    for key, color, label in (("recall", BLUE, "recall"), ("precision", ORANGE, "precision"),
                              ("f1", AQUA, "F1")):
        ax.plot(t, [r[key] for r in s], color=color, lw=2, label=label)
    ax.axvline(det["proposal_threshold"], color=INK2, lw=1, ls="--")
    ax.text(det["proposal_threshold"] + 0.01, 0.05, "proposal floor\n(recall ≥ 0.95)", fontsize=7, color=INK2)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="center left")
    _save(fig, "detector_validation_sweep.png")


def ablation_bars(results: dict) -> None:
    names = [k for k in results if not k.startswith("_")]
    for metric, label, fname in (("amf_f1", "Joint atypical-mitosis F1 (test)", "ablation_amf_f1.png"),
                                 ("det_f1", "Mitosis detection F1 (test)", "ablation_det_f1.png")):
        vals = [results[n]["test"][metric]["mean"] for n in names]
        sds = [results[n]["test"][metric]["sd"] for n in names]
        order = np.argsort(vals)
        fig, ax = plt.subplots(figsize=(7, 0.32 * len(names) + 1.2))
        _style(ax, label, "mean ± SD over 3 seeds")
        y = np.arange(len(names))
        final = results.get("_final_model", {}).get("name")
        colors = [ORANGE if names[i] in ("cascade_local", "cascade_final_context")
                  else AQUA if names[i] == final else BLUE for i in order]
        # Dot plot (not bars): the x-axis is deliberately zoomed, which bars must never be.
        ax.errorbar([vals[i] for i in order], y, xerr=[sds[i] for i in order], fmt="none",
                    ecolor=INK2, elinewidth=1, capsize=0, zorder=1)
        ax.scatter([vals[i] for i in order], y, c=colors, s=46, zorder=2,
                   edgecolors=SURFACE, linewidths=1.5)
        ax.set_yticks(y, [names[i] for i in order], fontsize=8)
        lo = min(vals) - 0.05
        ax.set_xlim(max(0, lo), max(vals) + 0.03)
        for yi, i in zip(y, order, strict=True):
            ax.text(vals[i] + sds[i] + 0.003, yi, f"{vals[i]:.3f}", va="center", fontsize=7, color=INK2)
        from matplotlib.patches import Patch

        ax.legend(handles=[Patch(color=ORANGE, label="cascade"), Patch(color=BLUE, label="joint variants"),
                           Patch(color=AQUA, label="final (val-selected)")], frameon=False, fontsize=8,
                  loc="lower right")
        ax.grid(axis="y", visible=False)
        _save(fig, fname)


def loto_heatmap(results: dict) -> None:
    loto = results.get("_loto_dinov3")
    if not loto:
        return
    setups = list(loto)
    tumors = list(loto[setups[0]]["folds"])
    grid = np.array([[loto[s]["folds"][t]["balanced_accuracy"]["mean"] for t in tumors] for s in setups])
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(setups) + 2.2))
    im = ax.imshow(grid, cmap="Blues", vmin=0.5, vmax=max(0.9, grid.max()), aspect="auto")
    ax.set_xticks(range(len(tumors)), [t.replace(" ", "\n", 1) for t in tumors], fontsize=7)
    ax.set_yticks(range(len(setups)), setups, fontsize=8)
    for i in range(len(setups)):
        for j in range(len(tumors)):
            v = grid[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.75 else INK)
    ax.set_title("Leave-one-tumour-out subtype balanced accuracy (held-out tumour)", loc="left",
                 fontsize=11, color=INK)
    fig.colorbar(im, ax=ax, fraction=0.025)
    _save(fig, "loto_subtype_ba.png")


def risk_coverage(results: dict) -> None:
    cal = results.get("_calibration_review")
    if not cal:
        return
    c = cal["risk_coverage"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    _style(ax, "Selective review on calibrated probabilities (test)", "coverage (fraction auto-decided)",
           "value")
    ax.grid(axis="y", color=GRID, lw=0.8)
    cov = [r["coverage"] for r in c]
    ax.plot(cov, [r["selective_risk_3class"] for r in c], color=BLUE, lw=2, marker="o", ms=4,
            label="3-class error among auto-decided")
    ax.plot(cov, [r["amf_recall_after_abstention"] for r in c], color=ORANGE, lw=2, marker="o", ms=4,
            label="AMF recall after abstention")
    ax.legend(frameon=False, fontsize=8)
    ax.invert_xaxis()
    _save(fig, "risk_coverage.png")


def main() -> None:
    results = json.loads((OUT_ROOT / "experiments" / "ablation_results.json").read_text())
    detector_sweep()
    ablation_bars(results)
    loto_heatmap(results)
    risk_coverage(results)


if __name__ == "__main__":
    main()
