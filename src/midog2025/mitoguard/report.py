"""Generate results tables (markdown) and figures from the experiment outputs."""

from __future__ import annotations

import json

from .common import OUT_ROOT
from .figures import ablation_bars, detector_sweep, loto_heatmap, risk_coverage

EXP = OUT_ROOT / "experiments"

ORDER = [
    ("A1", "cascade_local"), ("A2", "joint_hier_local"), ("A3", "flat3_local"),
    ("A3", "joint_hiernll_local"), ("A4", "joint_stopgrad_local"), ("A4", "joint_adapters_local"),
    ("A12", "joint_wide_local"), ("A5", "ctx_context_only"), ("A5", "ctx_concat"),
    ("A5", "ctx_gate"), ("A6", "ctx_gate_drop25"), ("A6", "ctx_gate_drop50"),
    ("A1", "cascade_final_context"), ("A5", "final_subtype_fused"), ("A7", "mining_none"),
    ("A7", "mining_hard"), ("A7", "mining_stratified"), ("A8", "final_focal"),
    ("A8", "final_supcon"), ("A9", "final_balanced"), ("A9", "final_groupdro"),
    ("A9", "final_stainaug"),
]


def ms(node, digits=3) -> str:
    return f"{node['mean']:.{digits}f} ± {node['sd']:.{digits}f}"


def ablation_table(r: dict) -> str:
    lines = ["| ID | Variant | Params | Det F1 | AMF F1 | AMF P | AMF R | Oracle BA | Oracle AUROC | "
             "FP @ matched recall | Recall @ matched | Mimic FP | Mimic-dense recall |",
             "|---|---|---:|---|---|---|---|---|---|---:|---:|---:|---:|"]
    for aid, name in ORDER:
        if name not in r:
            continue
        v = r[name]
        t, mr, o = v["test"], v["test_matched_recall"], v["oracle_subtype_test"]
        lines.append(
            f"| {aid} | `{name}` | {v['params']['mean']:,.0f} | {ms(t['det_f1'])} | {ms(t['amf_f1'])} | "
            f"{t['amf_precision']['mean']:.3f} | {t['amf_recall']['mean']:.3f} | {ms(o['balanced_accuracy'])} | "
            f"{o['auroc']['mean']:.3f} | {mr['fp_total']['mean']:.0f} | {mr['det_recall']['mean']:.3f} | "
            f"{mr['fp_mimic']['mean']:.0f} | {mr['mimic_dense_recall']['mean']:.3f} |")
    return "\n".join(lines)


def stats_table(r: dict, extra: dict) -> str:
    lines = ["| Contrast | Estimate | 95% CI | one-sided p | Holm p |", "|---|---:|---|---:|---:|"]
    for k, v in r["_statistics"]["primary"].items():
        lines.append(f"| {k} (primary) | {v['estimate']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
                     f"{v['p_one_sided']:.3f} | {v['p_holm']:.3f} |")
    for k, v in list(r["_statistics"]["secondary_unadjusted"].items()) + list(extra.items()):
        lines.append(f"| {k} (secondary/exploratory) | {v['estimate']:+.4f} | [{v['ci95'][0]:+.4f}, "
                     f"{v['ci95'][1]:+.4f}] | {v['p_one_sided']:.3f} | – |")
    return "\n".join(lines)


def by_tumor_table(r: dict, name: str) -> str:
    v = r[name]
    lines = ["| Tumour (test) | Det F1 | AMF F1 | Oracle subtype BA | GT mitoses | GT AMF |",
             "|---|---|---|---|---:|---:|"]
    for t, s in v["test_by_tumor"].items():
        o = v["oracle_subtype_by_tumor"].get(t, {})
        lines.append(f"| {t} | {ms(s['det_f1'])} | {ms(s['amf_f1'])} | "
                     f"{ms(o['balanced_accuracy']) if o else '–'} | {s['gt_mitoses']['mean']:.0f} | "
                     f"{s['gt_amf']['mean']:.0f} |")
    return "\n".join(lines)


def loto_table(side: dict) -> str:
    loto = side["_loto_dinov3"]
    tumors = list(next(iter(loto.values()))["folds"])
    head = "| Setup | " + " | ".join(t.replace("canine ", "c. ").replace("human ", "h. ") for t in tumors) \
        + " | Mean BA | Worst BA | Mean AUROC |"
    lines = [head, "|---|" + "---:|" * (len(tumors) + 3)]
    for name, v in loto.items():
        cells = " | ".join(f"{v['folds'][t]['balanced_accuracy']['mean']:.3f}" for t in tumors)
        lines.append(f"| {name} | {cells} | {v['mean_ba']:.3f} | {v['worst_ba']:.3f} | {v['mean_auroc']:.3f} |")
    return "\n".join(lines)


def a10_table(side: dict) -> str:
    lines = ["| Encoder (ViT-S/16, frozen) | Fusion | Mitosis-vs-imposter AUROC | AP | Subtype BA | Subtype AUROC | "
             "LOTO mean BA | LOTO worst BA |", "|---|---|---|---|---|---|---:|---:|"]
    for bb, r in side["_a10_backbones"].items():
        for fu in ("local", "gate"):
            v, s = r[fu]["oracle_verification_test"], r[fu]["oracle_subtype_test"]
            lines.append(f"| {bb} | {fu} | {ms(v['auroc'])} | {ms(v['ap'])} | {ms(s['balanced_accuracy'])} | "
                         f"{ms(s['auroc'])} | {r['loto_erm_wce']['mean_ba']:.3f} | {r['loto_erm_wce']['worst_ba']:.3f} |")
    return "\n".join(lines)


def sparsity_table(r: dict) -> str:
    lines = ["| Subtype labels kept | Model | AMF F1 | Oracle BA | Oracle AUROC |", "|---:|---|---|---|---|"]
    for frac, row in r["_label_sparsity"].items():
        for name, v in row.items():
            lines.append(f"| {float(frac):.0%} | `{name}` | {ms(v['amf_f1'])} | {ms(v['oracle_ba'])} | "
                         f"{ms(v['oracle_auroc'])} |")
    return "\n".join(lines)


def main() -> None:
    r = json.loads((EXP / "ablation_results.json").read_text())
    side = json.loads((EXP / "loto_backbone_results.json").read_text())
    extra = json.loads((EXP / "a6_exploratory_dropout_contrasts.json").read_text())
    r_fig = dict(r, **side)
    detector_sweep()
    ablation_bars(r)
    loto_heatmap(r_fig)
    risk_coverage(r)
    final = r["_final_model"]["name"]
    md = ["# MitoGuard generated results tables", "",
          "Generated by `python -m midog2025.mitoguard.report`. Mean ± SD over seeds 0/1/2 on the "
          "76-image specimen-disjoint test partition unless stated.", "",
          "## Ablations (end-to-end on detector proposals)", "", ablation_table(r), "",
          "## Hypothesis tests (specimen-level paired bootstrap, 2000 resamples)", "", stats_table(r, extra), "",
          f"## Final model (`{final}`) by tumour", "", by_tumor_table(r, final), "",
          "## Leave-one-tumour-out subtype generalisation (DINOv3)", "", loto_table(side), "",
          "## A10 encoder comparison (annotation candidates, oracle tasks)", "", a10_table(side), "",
          "## Simulated subtype-label sparsity", "", sparsity_table(r), ""]
    (OUT_ROOT / "results_tables.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
