# MitoGuard: GPU-scale execution report

**Executes:** `MitoGuard_Final_Research_Methodology.md` v2.0, Gates A–F, with the preregistered primary ablations (A1–A6, A12) re-run on a large, adapted encoder. Follows up the laptop-scale run in `MitoGuard_Execution_Report.md`.

**Run dates:** 27 November – 11 December 2026 · **Hardware:** 1 × NVIDIA RTX A5000 (24 GB), 16 CPU cores, 62 GB RAM

**Data:** MIDOG++ (503 released ROIs) + MIDOG 2025 Atypical Training Set. Same frozen split as the laptop run (300 train / 77 validation / 50 calibration / 76 test ROIs).

**Status:** Research results on an internal, specimen-disjoint test partition. These are not MIDOG 2025 leaderboard numbers, are not comparable to them, and support no clinical claim.

---

## 1. Bottom line

**Best model.** The validation-selected model is adapted DINOv3-H+ trained on the experts' vote fractions: three seeds, with logits averaged. On the 76 held-out test ROIs:

| Metric (test) | Selected model | 95% CI | Before the best-model campaign |
|---|---:|---|---:|
| Atypical vs normal AUROC | **0.962** | 0.949–0.972 | 0.928 |
| Atypical vs normal balanced accuracy | **0.895** | 0.870–0.918 | 0.854 |
| Mitosis vs mimic AUROC | **0.963** | – | 0.950 |
| Mitosis detection F1 | **0.844** | 0.818–0.867 | 0.835 |
| Joint atypical-mitosis F1 (detect and classify) | **0.635** | 0.578–0.688 | 0.564 |

- **Expert level on atypia.** On the test mitoses, the two pathologists who labelled every figure agree with each other at Cohen's κ 0.545. The model agrees with them at κ 0.53 and 0.60.
- **Only the AUROC targets can reach 0.95 honestly.** Balanced accuracy and detection F1 are capped by how often pathologists disagree on the labels themselves (§3.10).
- **Selection used validation only.** Every declared ensemble is reported, including those that score higher on test than the selected one. The best of those (the same models plus the majority-trained ones, with test-time augmentation) reaches AUROC 0.968 and balanced accuracy 0.905. That is inside the selected model's confidence intervals and was not chosen.

1. **The detector improved from F1 0.636 to 0.835 on test.** At the same 95%-recall proposal floor, it produces 2,554 test proposals instead of 19,597 (7.7× fewer).
2. **Adapting the encoder is what makes atypia learnable; scaling a frozen encoder is not.** With LoRA-adapted Phikon-v2 (ViT-L, pathology-pretrained), results over three seeds are:
   - joint atypical-mitosis (AMF) F1: 0.23 → **0.51**
   - oracle subtype balanced accuracy: 0.64 → **0.82**
   - subtype AUROC: 0.67 → **0.90**

   Frozen encoders, including the 1.1-billion-parameter Midnight, stay at balanced accuracy 0.62–0.65 inside the same pipeline. Frozen pretraining scale buys mitosis-versus-mimic discrimination, not atypia.
3. **Once adapted, the larger encoder helps atypia further.** Adapted the same way (3 seeds), Midnight raises joint AMF F1 to **0.56**, which is +0.052 over Phikon-v2 (paired 95% CI +0.026 to +0.084). Subtype balanced accuracy rises to **0.85** (+0.030), and detection F1 is unchanged. Midnight also beats Phikon-v2 with the better adapter placement: +0.043 (CI +0.015 to +0.075).
4. **No preregistered primary hypothesis is supported after Holm correction.**
   - Joint hierarchical learning equals the cascade: Δ joint AMF F1 +0.000, 95% CI ±0.022.
   - The residual context gate removes 9% of false positives versus local-only, against a 15% target (Holm p = 0.26).
   - Context dropout 0.5 gives +0.006 detection F1 over the plain gate. The CI excludes zero, but Holm p = 0.083.
   - The cascade keeps the best detection F1: 0.840 versus 0.828 for the final model, CI excluding zero.
5. **The context shortcut is smaller and controllable.** Replacing a true mitosis's context with background context flips 9.0% of them to "reject" in the gated model, and 3.7% with context dropout 0.5. The laptop figures were 13.9% and 9.0%.
6. **Held-out tumours.** Leave-one-tumour-out (LOTO) balanced accuracy is **0.760** (laptop 0.597), against 0.823 in-domain. Canine lymphoma is again the worst held-out domain (0.636).
7. **An adapted natural-image encoder is the best atypia encoder.** DINOv3 ViT-H+/16, pretrained on natural images and adapted with attention + MLP LoRA (3 seeds), scores higher than both pathology encoders:
   - subtype AUROC **0.953**, balanced accuracy **0.882**, joint AMF F1 **0.612**;
   - versus Phikon-v2 with the same adapters: joint AMF F1 +0.091 [+0.056, +0.130], AUROC +0.032 [+0.021, +0.044];
   - versus Midnight (MLP adapters): joint AMF F1 +0.048 [+0.019, +0.080]; versus Midnight with the same attention + MLP adapters: +0.051 [+0.019, +0.085].
   - Training it on the experts' vote fractions instead of the majority label adds AUROC +0.004 [+0.0004, +0.009] (3 seeds against 3).

   Frozen, it was also the best subtype probe (§3.2), and the MIDOG 2025 Track 2 winner used the same encoder. Pathology pretraining helps mitosis-versus-mimic discrimination when the encoder is frozen; it does not decide atypia once the encoder is adapted.
8. **Verification probabilities are calibrated without post-hoc scaling** (ECE 0.028). Subtype probabilities are not, and temperature scaling does not fix them (ECE 0.072 → 0.087).

Under decision rule §14 the outcome is unchanged with the large adapted encoder: there is no "superior multitask learning" claim. The defensible thesis is a provenance-audited, specimen-disjoint benchmark with two findings:
- encoder adaptation, not frozen scale or pathology pretraining, drives atypia recognition; the encoder choice matters only once it is adapted;
- a measurable, dropout-controllable context shortcut.

**Disclosures.**
- The adapters in the reported family sit on the MLP projections only, not on attention (§5). I re-ran the final configuration with adapters on attention as well (3 seeds). Subtype AUROC rose by 0.016 (95% CI 0.010–0.025), and no conclusion changed (§3.5).
- The adapted-Midnight run was planned as one seed. Seeds 1–2 were added after seed 0 finished, because one seed cannot carry a claim about scale; all three are reported. The gain shrank from +0.070 (seed 0 alone) to +0.052 (3 seeds), but held (§3.5).
- The best-model campaign (§3.10) was added after the results above, to find the strongest model the data support. Its ensembles were declared in three rounds. The second round was declared after the DINOv3-H+ single models had been scored on test. The third, with vote-trained members, was declared after two of the three vote-trained models had been scored, and was committed to git before it was scored. Selection is by a validation objective only, and every declared ensemble is reported.

## 2. What changed relative to the laptop run

| Component | Laptop run | GPU run |
|---|---|---|
| Proposal detector | ResNet18 FPN-lite, 0.5 µm/px, trained on the 300 train ROIs; training-object scores in-sample | ImageNet-22k ConvNeXt-S + 4-level FPN, native 0.25 µm/px, 512 px tiles, bf16, EMA, domain-balanced sampling. Trained with 5-fold ROI-grouped CV over all 427 development ROIs: every development ROI is scored by the fold model that never saw it. Test ROIs get a 5-model heatmap ensemble with flip TTA |
| Encoder | DINOv3 ViT-S/16, frozen, 128 px crops | Phikon-v2 ViT-L/16, LoRA rank 16 (α 32) trained end to end, 224 px crops. Local field of view 32 µm; frozen context branch at 96 µm |
| Variant training | Heads on cached embeddings | Every variant trained end to end (encoder adapters + head): 6 epochs, batch 64, bf16 |
| Seeds | 3 (heads only) | 3 (adapters and heads) → 21 adapted models |
| Encoder comparison (A10) | 2 ViT-S encoders | 6 encoders from 21 M to 1.1 B parameters (linear probes), plus the full frozen-feature suite on Midnight and Phikon-v2 |
| LOTO | Frozen DINOv3 heads | One adapted encoder per held-out tumour and seed (21 models) |
| Follow-ups of the final configuration | – | Phikon-v2 with adapters on attention + MLP (3 seeds); Midnight ViT-g/14 with the primary MLP adapters and with attention + MLP adapters (3 seeds each); DINOv3 ViT-H+/16 with attention + MLP adapters, trained on majority labels and on expert vote fractions (3 seeds each) |
| Best-model campaign | – | Declared logit ensembles selected on validation, 8-way dihedral test-time augmentation, training on the experts' vote fraction, and agreement with the individual experts (§3.10) |

**Unchanged, so numbers are directly comparable:**
- split, matching radius (7.5 µm) and evaluator
- threshold rules: τ_M maximises validation detection F1, τ_A maximises validation joint AMF F1, temperatures are fitted on the calibration partition
- head architecture, masked hierarchical losses, and score-aware verification
- specimen-level paired bootstrap (2,000 resamples) with Holm correction

## 3. Results

All results are on the 76 test ROIs (1,527 mitoses, 226 atypical). Values are mean ± SD over three seeds unless stated. Full tables: [results_tables.md](reports/generated/mitoguard_gpu/results_tables.md).

### 3.1 Detector (Gate B, A0)

| Detector | Partition | F1 | Precision | Recall | Recall at proposal floor 0.15 | Test proposals at floor |
|---|---|---:|---:|---:|---:|---:|
| Laptop | test | 0.636 | 0.694 | 0.587 | 0.948 | 19,597 |
| GPU | validation (out-of-fold) | 0.842 | 0.833 | 0.852 | 0.957 | – |
| GPU | test | **0.835** | 0.849 | 0.823 | 0.948 | **2,554** |

| Tumour (test) | GT mitoses | Laptop F1 | GPU F1 |
|---|---:|---:|---:|
| Human melanoma | 268 | 0.700 | **0.887** |
| Canine lymphoma | 391 | 0.657 | 0.866 |
| Canine mast cell tumour | 88 | 0.705 | 0.860 |
| Canine soft-tissue sarcoma | 183 | 0.609 | 0.846 |
| Human breast cancer | 338 | 0.692 | 0.825 |
| Canine lung | 223 | 0.490 | 0.774 |
| Human neuroendocrine | 36 | 0.205 | **0.379** |

Every tumour type improved. Human neuroendocrine tumour is still the clear failure domain (recall 0.31 on 36 mitoses).

![Detector F1 by tumour](reports/generated/mitoguard_gpu/figures/detector_f1_by_tumor.png)

### 3.2 Encoder probes (A10 at scale)

These are frozen embeddings with a linear probe; the C parameter is chosen on validation. Inputs are 224 px crops of 32 µm.

| Encoder | Params | Pretraining | Mitosis-vs-imposter AUROC (val / test) | Subtype AUROC (val / test) |
|---|---:|---|---|---|
| Midnight ViT-g/14 | 1.1 B | Pathology | **0.915 / 0.916** | 0.726 / 0.722 |
| DINOv3 ViT-H+/16 | 0.84 B | Natural images | 0.847 / 0.844 | 0.754 / 0.743 |
| Phikon-v2 ViT-L/16 | 0.3 B | Pathology | 0.872 / 0.868 | 0.723 / 0.742 |
| DINOv3 ViT-L/16 | 0.3 B | Natural images | 0.816 / 0.800 | 0.737 / 0.725 |
| Lunit ViT-S/16 | 22 M | Pathology | 0.801 / 0.807 | 0.719 / 0.682 |
| DINOv3 ViT-S/16 | 21 M | Natural images | 0.776 / 0.748 | 0.723 / 0.734 |

Two different behaviours show up:
- **Mitosis versus mimic** follows pathology pretraining and scale: AUROC rises from 0.75 to 0.92.
- **Atypical versus normal** is flat at 0.72–0.75 AUROC across a 50-fold range in parameters. The atypia signal is not linearly present in any frozen representation.

The LoRA family uses Phikon-v2, the strongest ViT-L-sized encoder. An adapted ViT-g costs roughly 6× more per step (§3.5).

![Encoder probes](reports/generated/mitoguard_gpu/figures/encoder_probe_auroc.png)

### 3.3 Primary hypotheses (adapted encoder, 3 seeds)

Specimen-level paired bootstrap over the 76 test ROIs (2,000 resamples), seeds averaged within each resample, Holm-adjusted across the five primary contrasts.

| Contrast | Metric | Estimate | 95% CI | p (one-sided) | Holm p | Verdict |
|---|---|---:|---|---:|---:|---|
| A2 joint hierarchy vs cascade | joint AMF F1 | +0.000 | [−0.023, +0.022] | 0.51 | 1.00 | Not supported |
| A3 hierarchy vs masked flat-3 | joint AMF F1 | −0.003 | [−0.035, +0.026] | 0.61 | 1.00 | Not supported |
| A5 residual gate vs local-only | FPs removed at matched validation recall | 15 (−9.2%) | [−3, +34] | 0.065 | 0.26 | Not supported (target ≥15% reduction) |
| A6 context dropout 0.5 vs gate | detection F1 | +0.006 | [+0.0005, +0.0115] | 0.017 | 0.083 | Not supported after correction; nominally positive |
| A12 matched-capacity joint vs cascade | joint AMF F1 | −0.001 | [−0.026, +0.019] | 0.56 | 1.00 | Not supported |

The secondary contrasts are unadjusted. They compare the final model (gate + dropout 0.5) with the cascade:
- **Joint AMF F1:** +0.007, CI [−0.016, +0.029]. No evidence of a difference.
- **Detection F1:** −0.012, CI [−0.022, −0.004]. The **cascade detects mitoses better**.
- **False positives:** dropout 0.5 removes 8 FPs relative to the plain gate, CI [−3, +21].

With the large adapted encoder the laptop conclusion is unchanged. A6 is no longer degenerate: the validation rule now selects dropout 0.5, so the contrast is testable. Its direction agrees with the context-shortcut finding.

### 3.4 Ablations (test, end to end)

| Variant | Detection F1 | Joint AMF F1 | AMF P / R | Oracle subtype BA | Oracle subtype AUROC | FP at matched recall | Laptop joint AMF F1 |
|---|---|---|---|---|---|---:|---:|
| A1 cascade | **0.840 ± 0.003** | 0.505 ± 0.006 | 0.52 / 0.50 | 0.824 ± 0.013 | 0.903 ± 0.003 | **129** | 0.228 |
| A2 joint hierarchy | 0.832 ± 0.002 | 0.506 ± 0.013 | 0.53 / 0.49 | 0.816 ± 0.021 | 0.902 ± 0.005 | 163 | 0.219 |
| A3 masked flat-3 | 0.833 ± 0.006 | 0.509 ± 0.009 | 0.48 / 0.54 | 0.805 ± 0.007 | 0.888 ± 0.009 | 158 | 0.210 |
| A5 residual gate | 0.822 ± 0.003 | 0.509 ± 0.024 | 0.49 / 0.53 | **0.827 ± 0.003** | **0.904 ± 0.003** | 148 | 0.239 |
| A6 gate + dropout 0.25 | 0.823 ± 0.001 | 0.507 ± 0.014 | 0.51 / 0.50 | 0.824 ± 0.005 | 0.902 ± 0.003 | 141 | 0.221 |
| **A6 gate + dropout 0.5 (final, validation-selected)** | 0.828 ± 0.003 | **0.512 ± 0.007** | 0.52 / 0.51 | 0.823 ± 0.011 | **0.904 ± 0.005** | 140 | 0.229 |
| A12 joint, matched width | 0.830 ± 0.006 | 0.505 ± 0.001 | 0.52 / 0.49 | 0.820 ± 0.015 | 0.900 ± 0.005 | 164 | 0.228 |

All seven variants lie within 0.007 joint AMF F1 of each other, and the seed SDs are 0.001–0.024. The doubling relative to the laptop run is common to every variant: it comes from the encoder and detector, not the head design. At validation-matched recall there are 129–164 false positives, against 1,940–2,909 on the laptop.

![Laptop vs GPU per variant](reports/generated/mitoguard_gpu/figures/ablation_laptop_vs_gpu.png)

### 3.5 Encoder scale versus encoder adaptation

The detector proposals, split, evaluator and threshold rules are identical across rows. The laptop row is the exception: it uses the laptop detector. Only the encoder changes, and whether it is adapted.

All rows use the validation-selected final configuration (context gate, dropout 0.5).

| Encoder | Adaptation | Seeds | Detection F1 | Joint AMF F1 | Joint AMF AP | Oracle subtype BA | Oracle subtype AUROC |
|---|---|---:|---|---|---|---|---|
| DINOv3 ViT-S/16 (laptop) | frozen | 3 | 0.629 ± 0.003 | 0.229 ± 0.020 | 0.141 ± 0.005 | 0.640 ± 0.014 | 0.673 ± 0.008 |
| Midnight ViT-g/14, 1.1 B | frozen | 3 | 0.822 ± 0.016 | 0.287 ± 0.015 | 0.227 ± 0.008 | 0.620 ± 0.009 | 0.674 ± 0.002 |
| Phikon-v2 ViT-L/16, 0.3 B | frozen | 3 | 0.819 ± 0.005 | 0.299 ± 0.020 | 0.281 ± 0.009 | 0.649 ± 0.007 | 0.728 ± 0.017 |
| Phikon-v2 ViT-L/16, 0.3 B | **LoRA, MLP (primary family)** | 3 | 0.828 ± 0.003 | 0.512 ± 0.007 | 0.506 ± 0.009 | 0.823 ± 0.011 | 0.904 ± 0.005 |
| Phikon-v2 ViT-L/16, 0.3 B | **LoRA, attention + MLP** | 3 | 0.829 ± 0.003 | 0.521 ± 0.014 | 0.533 ± 0.005 | 0.834 ± 0.007 | 0.921 ± 0.001 |
| Midnight ViT-g/14, 1.1 B | **LoRA, MLP** | 3 | 0.827 ± 0.003 | 0.564 ± 0.021 | 0.584 ± 0.019 | 0.854 ± 0.009 | 0.928 ± 0.002 |
| Midnight ViT-g/14, 1.1 B | **LoRA, attention + MLP** | 3 | 0.829 ± 0.003 | 0.561 ± 0.006 | 0.585 ± 0.034 | 0.856 ± 0.020 | 0.932 ± 0.001 |
| DINOv3 ViT-H+/16, 0.84 B (natural images) | **LoRA, attention + MLP** | 3 | 0.836 ± 0.005 | 0.612 ± 0.011 | 0.650 ± 0.021 | 0.882 ± 0.012 | 0.953 ± 0.005 |
| DINOv3 ViT-H+/16, 0.84 B (natural images) | **LoRA, attention + MLP; trained on expert votes** | 3 | 0.840 ± 0.002 | **0.622 ± 0.023** | **0.674 ± 0.010** | **0.889 ± 0.005** | **0.958 ± 0.003** |

Frozen rows are three head seeds on one fixed encoder; LoRA rows are seeds of the whole adapted model. Joint AMF AP is the threshold-free counterpart of joint AMF F1.

Scaling a frozen encoder 50-fold changes subtype balanced accuracy by less than 0.03. Adapting a mid-sized encoder raises it by 0.17–0.19 and roughly doubles end-to-end atypical F1. Detection F1 is set mostly by the detector: it is about the same with or without adaptation.

Paired contrasts use the specimen-level bootstrap of §3.3 (seeds averaged within each resample). They are sensitivity analyses, not preregistered, and unadjusted.

| Contrast (final configuration) | Seeds | Δ joint AMF F1 | Δ detection F1 | Δ oracle subtype BA | Δ oracle subtype AUROC | FPs removed at matched recall |
|---|---|---|---|---|---|---|
| Phikon-v2: attention + MLP vs MLP-only | 3 vs 3 | +0.009 [−0.005, +0.027] | +0.001 [−0.003, +0.007] | **+0.011 [+0.0004, +0.024]** | **+0.016 [+0.010, +0.025]** | +3 [−9, +14] |
| MLP LoRA: Midnight ViT-g/14 vs Phikon-v2 ViT-L/16 | 3 vs 3 | **+0.052 [+0.026, +0.084]** | −0.001 [−0.008, +0.007] | **+0.030 [+0.009, +0.052]** | **+0.023 [+0.011, +0.038]** | −7 [−21, +6] |
| Midnight ViT-g/14 (MLP LoRA) vs Phikon-v2 (attention + MLP LoRA) | 3 vs 3 | **+0.043 [+0.015, +0.075]** | −0.002 [−0.009, +0.005] | +0.019 [−0.001, +0.039] | +0.007 [−0.003, +0.017] | −10 [−26, +6] |
| Attention + MLP LoRA: DINOv3 ViT-H+/16 vs Phikon-v2 ViT-L/16 | 3 vs 3 | **+0.091 [+0.056, +0.130]** | +0.007 [−0.001, +0.016] | **+0.048 [+0.029, +0.072]** | **+0.032 [+0.021, +0.044]** | +3 [−14, +23] |
| DINOv3 ViT-H+/16 (attention + MLP LoRA) vs Midnight ViT-g/14 (MLP LoRA) | 3 vs 3 | **+0.048 [+0.019, +0.080]** | +0.009 [−0.000, +0.020] | **+0.029 [+0.008, +0.052]** | **+0.025 [+0.013, +0.039]** | +14 [−5, +33] |
| Midnight ViT-g/14: attention + MLP vs MLP-only | 3 vs 3 | −0.003 [−0.021, +0.014] | +0.002 [−0.003, +0.007] | +0.002 [−0.009, +0.014] | +0.004 [−0.004, +0.011] | +4 [−7, +16] |
| Attention + MLP LoRA: Midnight ViT-g/14 vs Phikon-v2 ViT-L/16 | 3 vs 3 | **+0.041 [+0.009, +0.072]** | −0.000 [−0.006, +0.006] | **+0.022 [+0.005, +0.038]** | +0.011 [−0.000, +0.021] | −6 [−25, +13] |
| Attention + MLP LoRA: DINOv3 ViT-H+/16 vs Midnight ViT-g/14 | 3 vs 3 | **+0.051 [+0.019, +0.085]** | +0.007 [−0.002, +0.017] | **+0.026 [+0.006, +0.050]** | **+0.022 [+0.009, +0.036]** | +10 [−9, +29] |
| DINOv3 ViT-H+/16: trained on expert votes vs majority labels | 3 vs 3 | +0.010 [−0.016, +0.035] | +0.003 [−0.003, +0.010] | +0.007 [−0.007, +0.018] | **+0.004 [+0.0004, +0.009]** | −8 [−17, +2] |

Bold marks a 95% CI that excludes zero. A negative "FPs removed" means more false positives.

**Adapter placement.** Adding adapters on the attention projections covers all 144 linear layers, with 8.5 M trainable parameters instead of 5.4 M. It improves atypia ranking slightly but consistently across specimens:
- AUROC +0.016 (95% CI +0.010 to +0.025; no bootstrap resample ≤ 0)
- balanced accuracy +0.011 (CI +0.000 to +0.024)

End-to-end joint AMF F1 (+0.009) and detection F1 (+0.001) do not change significantly. The MLP-only family therefore slightly understates what adaptation achieves, but no conclusion changes:
- every contrast in §3.3–§3.4 compares variants with identical adapters;
- the placement effect is about a tenth of the adaptation effect.

**Scale under adaptation (3 seeds).** Midnight ViT-g/14 was trained in the final configuration with the same MLP LoRA (12.8 M trainable parameters with the head). Gradient checkpointing keeps batch 64 within 24 GB, at 2.2–2.4 h per model against about 0.4 h for Phikon-v2. Against the Phikon-v2 MLP family:
- **Joint AMF F1** rises by 0.052 [+0.026, +0.084]. Atypical precision and recall both improve: 0.58 / 0.55 against 0.52 / 0.51.
- **Subtype classification** improves: balanced accuracy +0.030 [+0.009, +0.052], AUROC +0.023 [+0.011, +0.038].
- **Detection** does not change: F1 −0.001 [−0.008, +0.007]. Midnight has 7 more false positives at matched recall [−6, +21], which is not significant.

Frozen, the larger encoder did not help atypia at all. Adapted, it helps the atypia arm, but not mitosis verification. Three checks support the result:
- **Seeds.** All three Midnight seeds (joint AMF F1 0.541–0.582) score above all six Phikon-v2 runs (0.503–0.533). Seed 0 was the best of the three, which is why the estimate fell from +0.070 to +0.052 when seeds 1–2 were added.
- **Adapter placement.** Midnight with MLP adapters also beats Phikon-v2 with attention + MLP adapters on joint AMF F1: +0.043 [+0.015, +0.075]. With attention + MLP adapters on both encoders (3 seeds each) the gain is the same: +0.041 [+0.009, +0.072]. It is therefore not an artefact of the MLP-only placement. For Midnight itself, adding attention adapters changes nothing measurable: AUROC +0.004 [−0.004, +0.011], joint AMF F1 −0.003 [−0.021, +0.014].
- **Not threshold luck.** The threshold-free measures agree. Joint AMF AP is 0.584, against 0.506 (MLP) and 0.533 (attention + MLP). Oracle subtype PR-AUC is 0.752, against 0.676 and 0.702.

Two caveats remain:
- **Model selection could not see the gain.** The validation composite used for selection (verification AP + subtype AUROC) puts Midnight level with attention + MLP Phikon-v2: mean 1.861 against 1.860. On test, AUROC is also nearly level: 0.928 against 0.921, paired +0.007 [−0.003, +0.017]. The gain lies in the precision–recall regime, which AUROC barely reflects when atypical figures are only 15% of mitoses.
- **Not a pure scale effect.** Midnight and Phikon-v2 also differ in pretraining data and patch size (14 versus 16 px). This compares two encoders; it is not a scaling law.

**A natural-image encoder, adapted (3 seeds).** DINOv3 ViT-H+/16 (0.84 B parameters, pretrained on natural images) was adapted with attention + MLP LoRA in the final configuration. That is 160 adapted linear layers and 15.5 M trainable parameters with the head, at about 1.5 h per model with gradient checkpointing. Its frozen probe was already the best for subtype (§3.2), and the MIDOG 2025 Track 2 winner adapted the same encoder (Balezo et al., arXiv:2508.21041, rank-8 LoRA on the query and value projections).

It is the strongest encoder on every atypia measure:
- **Against Phikon-v2 with the same adapters:** joint AMF F1 +0.091 [+0.056, +0.130], balanced accuracy +0.048, AUROC +0.032.
- **Against Midnight (MLP adapters):** joint AMF F1 +0.048 [+0.019, +0.080], AUROC +0.025 [+0.013, +0.039].
- **Selection could see it.** Its validation composite (1.890–1.901) is above every other family (Midnight 1.857–1.865), so validation-based selection would have picked it without looking at test.
- **Detection improves slightly** (F1 0.836 against 0.827–0.829), and the context shortcut stays small: 1.1–2.2% of mitoses flip to "reject" under background context.
- **Against Midnight with the same attention + MLP adapters:** joint AMF F1 +0.051 [+0.019, +0.085], AUROC +0.022 [+0.009, +0.036].

**Training on the experts' votes (3 seeds).** Track 2 labels are a vote of two or three experts. The default subtype target is the majority label (0 or 1). The vote-trained models use the fraction of experts who called the figure atypical instead (0, ⅓, ⅔ or 1), so a disputed figure carries a soft target. Everything else is unchanged, including evaluation against the majority label. On DINOv3-H+ with attention + MLP adapters:
- AUROC rises by a small but consistent amount: +0.004 [+0.0004, +0.009]. Balanced accuracy (+0.007), joint AMF F1 (+0.010) and detection F1 (+0.003) move in the same direction, but none of those changes is significant.
- Validation saw the gain too: the validation composite is 1.904–1.905, above all three majority-trained seeds (1.890–1.901).
- Seeds vary less (subtype balanced accuracy ± 0.005 against ± 0.012), and the context shortcut shrinks: 0.6% of mitoses flip to "reject" under background context (seed 0), against 2.2%.

The step was added during the best-model campaign (§3.10), after the majority-trained DINOv3-H+ models had been scored.

The scale story therefore needs a qualifier. Frozen, pathology pretraining and size help mitosis-versus-mimic discrimination (§3.2). Adapted, the best atypia encoder here is a general-purpose one; scale and pathology pretraining do not order the encoders.

![Scale vs adaptation](reports/generated/mitoguard_gpu/figures/scale_vs_adaptation.png)

### 3.6 Context: value and shortcut risk (H1)

Context-swap diagnostic: each test mitosis's context embedding is replaced by background context from another image.

| Model | Mean Δp_M for mitoses | Mitoses flipped to reject (GPU) | Laptop |
|---|---:|---:|---:|
| Residual gate | −0.056 | 9.0% | 13.9% |
| Gate + dropout 0.25 | −0.037 | 6.5% | 9.3% |
| Gate + dropout 0.5 (final) | −0.020 | **3.7%** | 9.0% |

The adapted model still learns a "mitoses are not in background-looking tissue" prior, but depends on it less than the frozen model did. Dropout 0.5 cuts the effect by a factor of about 2.4. Imposters flipped to "accept" stay at or below 1.3%.

**Proxy caveat (unchanged).** MIDOG++ has no necrosis or inflammation masks, so "difficult regions" are approximated by expert-labelled imposters.

### 3.7 Subtype generalisation to unseen tumour types (LOTO)

For each held-out tumour, the setup is as follows:
- **Model:** a subtype-only head with a LoRA-adapted Phikon-v2.
- **Training data:** train-partition mitoses of the other six tumour types.
- **Threshold:** maximises balanced accuracy on their validation mitoses.
- **Test set:** all annotated mitoses of the held-out tumour.

This is 3 seeds × 7 tumours.

| Held-out tumour | LOTO BA (GPU, adapted) | LOTO AUROC | LOTO BA (laptop, frozen) | In-domain BA, final model |
|---|---:|---:|---:|---:|
| Human neuroendocrine | 0.819 | 0.897 | 0.608 | 0.763 (3 AMFs) |
| Human melanoma | 0.793 | 0.885 | 0.618 | 0.819 |
| Canine soft-tissue sarcoma | 0.783 | 0.868 | 0.594 | 0.773 |
| Canine lung | 0.781 | 0.885 | 0.575 | 0.838 |
| Human breast cancer | 0.763 | 0.848 | 0.624 | 0.825 |
| Canine mast cell tumour | 0.745 | 0.853 | 0.593 | 0.806 |
| Canine lymphoma | **0.636** | 0.763 | 0.570 | 0.749 |
| **Mean** | **0.760** | **0.857** | 0.597 | 0.823 (pooled) |

The held-out gain over the laptop is +0.163 balanced accuracy, far above H2's 2 pp target, but it comes from adaptation, not from contrastive or stain interventions. The domain gap is about 0.06 BA (0.823 in-domain → 0.760 held-out). Canine lymphoma is the worst held-out domain in both runs. This is a property of that tumour's atypia morphology or labelling, not of the encoder.

![LOTO](reports/generated/mitoguard_gpu/figures/loto_subtype_ba.png)

### 3.8 Calibration and selective review (A11)

Final model, seed 0. Temperatures are fitted on the calibration partition: T_M = 1.01, T_A = 1.26.

| Test | Verification ECE | Verification Brier | Subtype ECE | Subtype Brier |
|---|---:|---:|---:|---:|
| Uncalibrated | **0.028** | 0.121 | 0.072 | 0.093 |
| Temperature-scaled | 0.029 | 0.121 | 0.087 | 0.092 |

The verifier comes out calibrated (T_M ≈ 1; the laptop needed T_M = 0.41). Subtype probabilities carry the base-rate shift of the class-weighted loss, which a single temperature cannot remove. The laptop recommendation stands: use Platt scaling or prior correction for p_A.

| Uncertainty band δ | Auto-decided | 3-class error among auto-decided | Referrals / mm² | AMF recall among auto-decided |
|---:|---:|---:|---:|---:|
| 0 | 100% | 21.1% | 0 | 0.416 |
| 0.05 | 93.0% | 19.0% | 1.2 | 0.367 |
| 0.10 | 85.1% | 16.8% | 2.5 | 0.283 |
| 0.20 | 68.6% | 12.5% | 5.3 | 0.062 |

The 3-class error is computed over detector proposals. The GPU detector's proposal set is 7.7× smaller and consists mostly of hard candidates, so this error is **not comparable** with the laptop's 6.4%, which was diluted by easy background. Referral workload per mm² is comparable: 2.5 referrals/mm² at δ = 0.10, against 6.2 on the laptop. As before, review concentrates on atypical candidates. Any review policy must route referred atypical candidates to a pathologist and must not be described as automated AMF detection.

![Risk–coverage](reports/generated/mitoguard_gpu/figures/risk_coverage.png)

### 3.9 Final model by tumour, seed ensemble, examples

| Tumour (test) | Detection F1 | Joint AMF F1 | Oracle subtype BA | GT mitoses / AMF |
|---|---|---|---|---:|
| Human melanoma | 0.884 ± 0.003 | **0.613 ± 0.003** | 0.819 ± 0.004 | 268 / 59 |
| Canine mast cell tumour | 0.847 ± 0.004 | 0.524 ± 0.043 | 0.806 ± 0.043 | 88 / 25 |
| Human breast cancer | 0.823 ± 0.005 | 0.519 ± 0.009 | 0.825 ± 0.012 | 338 / 72 |
| Canine lymphoma | 0.870 ± 0.008 | 0.401 ± 0.087 | 0.749 ± 0.046 | 391 / 33 |
| Canine lung | 0.740 ± 0.001 | 0.397 ± 0.045 | 0.838 ± 0.054 | 223 / 18 |
| Canine soft-tissue sarcoma | 0.816 ± 0.007 | 0.379 ± 0.070 | 0.773 ± 0.037 | 183 / 16 |
| Human neuroendocrine | **0.385 ± 0.028** | 0.333 ± 0.289 | 0.763 ± 0.083 | 36 / 3 |

The worst cases improved most relative to the laptop:
- Canine lymphoma joint AMF F1: 0.018 → 0.401.
- Canine soft-tissue sarcoma subtype BA: 0.493 → 0.773.

Per-tumour AMF counts are small (3–72), so read these as failure signals, not estimates.

**Seed ensemble of the final configuration** (3 seeds, logits averaged; exploratory, not used for any hypothesis):
- detection F1 0.830 (P 0.877, R 0.788)
- joint AMF F1 0.501 (P 0.578, R 0.442)
- oracle subtype BA 0.848, AUROC 0.911

Ensembling helps oracle subtype ranking but not end-to-end AMF F1, which is bounded by detection recall and threshold transfer.

The gallery below shows test-set examples from the final model in five groups, with p_M and p_A:
- correctly called atypical figures
- correctly called normal figures
- atypical figures called normal
- rejected mimics
- false positives

The exported predictions are in `final_test_predictions.csv` (one row per test proposal, with calibrated class probabilities and a review flag).

![Prediction gallery](reports/generated/mitoguard_gpu/figures/prediction_gallery.png)

### 3.10 Best-model campaign: ensembles, test-time augmentation and agreement with pathologists

This section asks how strong a model the data honestly support. Three rules kept test out of every choice:
- **Declared ensembles.** Ensembles were declared before scoring, in three rounds, and every one is reported. Round 2 was declared after the DINOv3-H+ single models were scored. Round 3, with the vote-trained models, was declared after two of them were scored and committed to git before scoring.
- **Same evaluator.** An ensemble averages its members' logits. The unchanged evaluator sets every threshold on validation.
- **Validation objective.** Selection maximises verification AP + subtype AUROC + joint AMF AP on validation. The third term is the precision–recall term recommended in §6, because the first two saturate (§3.5).

**Declared ensembles (test).** "×3" means the three seeds of one adapted family. The validation-selected ensemble is in bold.

| Ensemble (models) | Round | Validation objective | Subtype AUROC | Subtype BA | Subtype PR-AUC | Detection F1 | Joint AMF F1 | Mitosis-vs-mimic AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DINOv3-H+ vote-trained ×3** | 3 | **2.669** | **0.962** | **0.895** | **0.841** | **0.844** | **0.635** | **0.963** |
| DINOv3-H+ vote-trained ×3, TTA | 3 | 2.667 | 0.966 | 0.903 | 0.854 | 0.846 | 0.627 | 0.963 |
| DINOv3-H+ majority- + vote-trained ×6, TTA | 3 | 2.666 | 0.968 | 0.905 | 0.862 | 0.841 | 0.631 | 0.963 |
| DINOv3-H+ ×3, TTA | 2 | 2.642 | 0.966 | 0.890 | 0.851 | 0.844 | 0.637 | 0.961 |
| DINOv3-H+ ×3 + Midnight MLP ×3 | 2 | 2.642 | 0.961 | 0.895 | 0.838 | 0.840 | 0.609 | 0.958 |
| DINOv3-H+ vote-trained + Midnight att+MLP + Phikon-v2 att+MLP ×9, TTA | 3 | 2.639 | 0.960 | 0.896 | 0.831 | 0.843 | 0.593 | 0.960 |
| DINOv3-H+ + Midnight att+MLP + Phikon-v2 att+MLP ×9, TTA | 2 | 2.635 | 0.962 | 0.903 | 0.830 | 0.839 | 0.623 | 0.958 |
| DINOv3-H+ ×3 | 2 | 2.631 | 0.962 | 0.887 | 0.836 | 0.845 | 0.624 | 0.960 |
| DINOv3-H+ ×3 + Midnight att+MLP ×3 | 2 | 2.631 | 0.963 | 0.888 | 0.840 | 0.840 | 0.584 | 0.959 |
| DINOv3-H+ + Midnight MLP + Phikon-v2 att+MLP ×9 | 2 | 2.630 | 0.958 | 0.896 | 0.823 | 0.839 | 0.604 | 0.957 |
| DINOv3-H+ ×3 + Phikon-v2 att+MLP ×3 | 2 | 2.627 | 0.959 | 0.884 | 0.824 | 0.839 | 0.617 | 0.959 |
| DINOv3-H+ + Midnight att+MLP + Phikon-v2 att+MLP ×9 | 2 | 2.623 | 0.959 | 0.895 | 0.826 | 0.842 | 0.624 | 0.958 |
| All adapted final-configuration models ×15 | 2 | 2.614 | 0.954 | 0.878 | 0.810 | 0.838 | 0.605 | 0.956 |
| Midnight MLP ×3 + Phikon-v2 att+MLP ×3 | 1 | 2.575 | 0.941 | 0.875 | 0.769 | 0.833 | 0.573 | 0.953 |
| Midnight MLP + att+MLP ×6 | 1 | 2.574 | 0.943 | 0.873 | 0.785 | 0.831 | 0.608 | 0.953 |
| Phikon-v2 ×6 + Midnight ×6 | 1 | 2.574 | 0.942 | 0.872 | 0.775 | 0.834 | 0.569 | 0.953 |
| Midnight att+MLP ×3 + Phikon-v2 att+MLP ×3 | 1 | 2.570 | 0.946 | 0.879 | 0.782 | 0.836 | 0.588 | 0.954 |
| Midnight MLP-LoRA ×3 | 1 | 2.570 | 0.938 | 0.866 | 0.774 | 0.829 | 0.597 | 0.952 |
| Midnight att+MLP-LoRA ×3 | 1 | 2.558 | 0.944 | 0.871 | 0.783 | 0.835 | 0.588 | 0.954 |
| Phikon-v2 att+MLP ×3, TTA | 2 | 2.529 | 0.931 | 0.847 | 0.719 | 0.832 | 0.519 | 0.952 |

The selected model against the earlier best model (Midnight with MLP adapters, seed-averaged single models), by specimen-level paired bootstrap:
- **Atypia:** subtype AUROC +0.034 [+0.021, +0.049]; balanced accuracy +0.042 [+0.022, +0.065].
- **End to end:** joint AMF F1 +0.072 [+0.029, +0.112]; detection F1 +0.017 [+0.006, +0.030]; 23 fewer false positives at matched recall [1, 48].

Against the majority-trained DINOv3-H+ single models, it adds AUROC +0.009 [+0.005, +0.014] and balanced accuracy +0.013 [+0.000, +0.024]. Joint AMF F1 (+0.023 [−0.015, +0.058]) and detection F1 (+0.008 [−0.001, +0.017]) do not change significantly.

Three points for reading the table:
- **Seed ensembling** adds about 0.01 AUROC to every family.
- **Every ensemble containing DINOv3-H+ beats every ensemble without it** on the validation objective (2.614–2.669 against 2.529–2.575) and on test AUROC (0.954–0.968 against 0.931–0.946). Adding pathology encoders to a DINOv3-H+ ensemble raised the validation objective once (Midnight MLP, 2.642 against 2.631). It left the objective level once (Midnight attention + MLP) and lowered it in the other six combinations.
- **Selection did not pick the test-best row.** On test, the vote-trained and majority-trained DINOv3-H+ models together with TTA have the highest AUROC (0.968) and balanced accuracy (0.905). The top three rows are within 0.003 of each other on the validation objective, so validation cannot separate them, and all three lie within each other's confidence intervals. The report keeps the validation choice.

**Test-time augmentation (TTA).** Each crop is scored in its 8 rotations and flips, and the logits are averaged. Mean per-model test values (3 seeds each) changed as follows:

| Family | Subtype AUROC | Subtype BA | Joint AMF F1 | Detection F1 |
|---|---|---|---|---|
| Phikon-v2, attention + MLP LoRA | 0.921 → 0.927 | 0.834 → 0.839 | 0.521 → 0.526 | 0.829 → 0.830 |
| Midnight, attention + MLP LoRA | 0.932 → 0.941 | 0.856 → 0.879 | 0.561 → 0.572 | 0.829 → 0.828 |
| DINOv3-H+, attention + MLP LoRA | 0.953 → 0.960 | 0.882 → 0.889 | 0.612 → 0.621 | 0.836 → 0.840 |
| DINOv3-H+, vote-trained | 0.958 → 0.963 | 0.889 → 0.891 | 0.622 → 0.630 | 0.840 → 0.843 |

TTA raises test AUROC by 0.005–0.009 in every family. Validation does not see the gain: with TTA, the vote-trained ensemble scores 2.667 against 2.669 without it, so selection keeps the cheaper single-view model. The MIDOG 2025 report likewise found no relevant gain from TTA. Without augmentation, the TTA code reproduces the cached logits to within 0.0006 for Phikon-v2 and DINOv3-H+, and to within 0.025 for Midnight (bf16 arithmetic of the 1.1 B model at a different batch size).

**Agreement with the individual pathologists.** Track 2 labels are a vote. Experts 1 and 2 label every figure, and expert 3 labels 754 of the 1,527 test mitoses, including every disagreement. All raters agree on 84.8% of test mitoses.

| Rater or model (test) | κ vs expert 1 | κ vs expert 2 | Balanced accuracy vs majority | AUROC vs majority | AUROC, unanimous figures | Balanced accuracy, unanimous figures |
|---|---:|---:|---:|---:|---:|---:|
| Expert 1 | – | 0.545 | 0.865* | – | – | – |
| Expert 2 | 0.545 | – | 0.920* | – | – | – |
| Midnight, MLP LoRA (single model, seed 0) | 0.445 | 0.522 | 0.846 | 0.927 | 0.960 | 0.895 |
| DINOv3-H+ ×3, majority-trained | 0.458 | 0.565 | 0.887 | 0.962 | 0.984 | 0.915 |
| **Selected model: DINOv3-H+ ×3, vote-trained** | **0.527** | **0.603** | **0.895** | **0.962** | **0.985** | **0.926** |

\* Optimistic: each expert's own vote is part of the majority.

![Model vs experts](reports/generated/mitoguard_gpu/figures/model_vs_experts_kappa.png)

**What this means for a 95% target.**
- **Ranking measures can reach 0.95, and do.** Atypical-vs-normal AUROC is 0.962 (CI 0.949–0.972), and 0.985 on the figures all raters agree on. Mitosis-vs-mimic AUROC is 0.963.
- **Balanced accuracy cannot honestly reach 0.95.** It would require agreeing with the majority more closely than either expert who forms it does (0.865 and 0.920, both inflated by their own vote). The remaining errors sit on the figures the experts dispute.
- **Detection F1 is capped the same way.** The MIDOG 2025 organisers report Cohen's κ 0.48 between the two initial raters for detection and 0.68 for atypia on their test set (Aubreville et al., arXiv:2606.07368).
- **A higher number would be a warning sign.** On this test set, a balanced accuracy or detection F1 of 0.95 could only come from tuning on test.

**Context, not a comparison.** The MIDOG 2025 hidden test has 365 ROIs from 122 cases and 12 tumour types, including random and deliberately difficult ROIs (arXiv:2606.07368). On it:
- **Track 1:** the top detection F1 was 0.740 (Lv et al.).
- **Track 2:** the top balanced accuracy was 0.908, with AUROC 0.970 (Balezo et al., adapted DINOv3-H+). The best AUROC was 0.971 (Yamagishi et al.).

Our test has 76 hotspot ROIs from the 7 training tumour types. Our numbers are in-distribution results, not leaderboard results.

## 4. Verdict against the methodology's questions

1. **Does masked hierarchical joint supervision improve end-to-end AMF detection over an equal-capacity cascade?** No, and this now holds with a large adapted encoder too. Joint, flat, cascade and matched-capacity variants are equivalent within ±0.02 joint AMF F1, and the cascade keeps the best detection F1.
2. **Does gated context verification reduce difficult-region false positives without suppressing genuine mitoses?** Only modestly: 9% fewer FPs than local-only, against a 15% target. Context also costs about 1.2 pp detection F1 against the cascade. Context dropout 0.5 shrinks the shortcut 2.4-fold and is the validation-selected setting.
3. **Do morphology-aware training and stain perturbation improve subtype generalisation?** These interventions were not re-tested at GPU scale because they moved held-out BA by ≤ 0.6 pp on the laptop. **Encoder adaptation** moved held-out BA by +16 pp. Held-out performance (0.760) is reported separately from in-domain (0.823), as §14 requires.
4. **Can calibrated probabilities reduce automated errors at a measured review workload?** Yes: 3-class error among auto-decided proposals falls from 21.1% to 16.8% at 2.5 referrals/mm². Atypical candidates are again preferentially referred, so AMF counting still depends on human review.

## 5. Deviations, amendments and integrity notes

- **LoRA placement (disclosed deviation).**
  - *Specification:* rank-16 adapters on attention and MLP projections.
  - *What ran:* the installed `transformers` (5.x) names the Dinov2 attention projections `q_proj/k_proj/v_proj/o_proj`. The target list only knew the older `query/key/value/dense` names, so the adapters attached to the MLP projections only. That is fc1 and fc2 in all 24 blocks: 48 of 144 linear layers, 5.36 M trainable parameters including the head. All 21 family models and the 21 LOTO models share this configuration, so every contrast in §3.3–§3.4 is internally consistent.
  - *How it surfaced:* the Midnight run found no target layers and stopped.
  - *Fix:* placement is now an explicit option. `--lora-scope mlp` is the default and reproduces the reported models exactly; `--lora-scope all` adds attention. Unit tests cover both naming schemes.
  - *Check:* I re-ran the final configuration with attention + MLP adapters (3 seeds). Results (§3.5):
    - subtype AUROC +0.016 [+0.010, +0.025]
    - balanced accuracy +0.011 [+0.000, +0.024]
    - joint AMF F1 +0.009 [−0.005, +0.027]

    This small gain leaves every between-variant contrast untouched.
- **Midnight follow-up scope.** The adapted Midnight run was planned as one exploratory seed, because each model takes over 2 h. Seeds 1–2 were added after seed 0 finished, because a single seed cannot carry a claim about scale. The configuration was fixed beforehand, nothing was selected on test, and all three seeds are reported. The contrast against attention + MLP Phikon-v2 was added after the replication, as a check on the placement confound. Like the other follow-up contrasts it is unadjusted.
- **The detector uses all development ROIs.** Train, validation and calibration ROIs enter the 5-fold detector CV. Every development ROI's proposals and scores come from a model that never saw it, so stage-2 training and threshold selection see realistic out-of-sample scores. This removes the laptop run's caveat about in-sample detector scores. Test ROIs were never used for training or selection.
- **Context branch.** The context branch uses the frozen encoder's 96 µm embedding. Only the local branch is adapted, as the methodology's "lightweight context branch" specifies.
- **LOTO scope.** LOTO covers the adapted subtype pathway; the detector was not retrained per held-out tumour.
- **Interruptions.** Host reboots on 30 Nov, 7 Dec and 8 Dec interrupted training. Each (variant, seed) result is written when that model finishes, and resumption restarts any unfinished model from scratch, so no model was trained across an interruption.
- **No test-set selection.**
  - Head architecture and losses are the laptop run's, unchanged.
  - LoRA hyper-parameters (rank 16, 6 epochs, learning rates) were fixed in advance and not tuned.
  - The encoder was chosen by the validation probe ranking.
  - All of this was settled before any test evaluation of the family.
  - The final model was chosen by the preregistered validation composite.
- **Best-model campaign (§3.10).**
  - Ensembles were declared in three rounds. Round 2 was declared after the DINOv3-H+ single models had been scored on test. Round 3, the ensembles with vote-trained members, was declared after two of the three vote-trained single models had been scored on test, and before any vote-trained ensemble or TTA result existed. The round-3 declaration was committed to git before it was scored (commit e1ed8d1). Every declared ensemble is reported, and the selected one is chosen by a validation objective.
  - Training on the experts' vote fractions was added during the campaign, after the majority-trained DINOv3-H+ models had been scored. Nothing else changed: same encoder, adapters, schedule, seeds and evaluation against the majority label. All three seeds are reported.
  - That objective adds joint AMF AP to the preregistered composite, as §6 recommended. It is used for the campaign only; the §3.3–§3.5 results keep the preregistered composite.
  - DINOv3-H+ used the same adapters, schedule, crops and head as the other follow-ups. Its context branch is its own frozen 96 µm embedding, extracted like those of the other encoders.
- **Interruptions during the campaign.** On 9 December, three GPU jobs at once exhausted memory and stopped the Midnight attention + MLP run during seed 1. Seed 0 had finished and was kept; seeds 1–2 were rerun from scratch and finished on 11 December. A host reboot on 10 December came after the DINOv3-H+ models had finished. Jobs have since run at most two at a time, and no model was trained across an interruption.
- **Not executed:**
  - YOLO-family detector
  - external datasets (AMi-Br, MITOS WSI)
  - the hidden MIDOG 2025 test set and Docker submission
  - tissue masks for necrosis and inflammation
  - the secondary ablations A4, A7–A9 with the adapted encoder (laptop effects ≤ 0.008)

## 6. Recommended next steps (in priority order)

1. **Lock adaptation as the method's core, with DINOv3-H+ as the encoder.** The A10/LoRA axis is the only one with large, reproducible effects. Adapted DINOv3-H+ (attention + MLP adapters) is the best encoder on every atypia measure, and costs about 1.5 h per model. Train it on the experts' vote fractions, which costs nothing extra. Use the validation-selected model (§3.10) as the reference system and the cascade as the detection reference.
2. **Validate externally before any external claim.** The best-model numbers are in-distribution. The next result that matters is the same model on data it has never seen: AMi-Br (after removing its MIDOG 2021 overlap), the MIDOG 2025 Docker path and held-out tumour types (LOTO with DINOv3-H+).
3. **Fix subtype calibration** with Platt scaling or prior correction before reporting review-workload numbers for p_A.
4. **Target the failure domains:**
   - human neuroendocrine detection (F1 0.39; recall 0.31)
   - canine lymphoma atypia (held-out BA 0.64; joint AMF F1 0.40)
5. **Extend the validation objective** in two ways:
   - add an adverse-region term, so that selection can see the context shortcut;
   - add atypical PR-AUC or joint AMF AP, which separate encoders where AUROC saturates (§3.5).

   Make context dropout ≥ 0.5 the default.
6. **Paper framing (§14):** specimen-disjoint, provenance-audited benchmark. The headline findings are:
   - adaptation, not frozen scale or pathology pretraining, decides atypia, with expert-level agreement once adapted
   - the context-shortcut diagnostic and its dropout control
   - honest held-out-domain reporting

## 7. Reproduce

```bash
bash scripts/run_gpu_pipeline.sh   # documented sequence; each stage is resumable
```

The script runs, in order:
- registry and TIFF decode to NVMe memory-maps
- 5-fold detector and proposals
- encoder probes
- candidates and embeddings
- LoRA family (`--lora-scope mlp`, 3 seeds)
- final model, calibration and export
- LOTO
- frozen-feature suites
- follow-ups
- best-model campaign: DINOv3-H+ and Midnight attention + MLP LoRA, vote-fraction training (`--soft-labels`), TTA (`gpu_tta`), declared ensembles (`gpu_ensemble`) and expert agreement (`human_ceiling`)
- report: `python -m midog2025.mitoguard.gpu_report`

| Stage (A5000) | GPU time |
|---|---|
| Detector, 5 folds × 7,000 steps | 3 h 13 min training + about 40 min whole-ROI inference |
| Encoder probes (6 encoders, 26,286 crops each) | under 1 h |
| LoRA family (21 adapted models) | about 9 h, of which 8.1 h is training |
| LOTO (21 adapted models) | 2.1 h |
| Frozen-feature suites (Midnight, Phikon-v2) | about 40 min, CPU, alongside LoRA training |
| Follow-up: Phikon-v2 attention + MLP LoRA (3 models) | 1.4 h training |
| Follow-up: Midnight ViT-g MLP LoRA (3 models; gradient checkpointing, 9.5 GiB peak) | 7.0 h training (2.2–2.4 h per model), plus about 4 min evaluation each |
| Best-model campaign: DINOv3-H+ attention + MLP LoRA, majority- and vote-trained (6 models), with its context features; Midnight attention + MLP LoRA (3 models); 8-way TTA (12 models) | about 22 h of GPU wall-clock time (9 Dec 22:46 – 10 Dec 06:52 and 10 Dec 14:31 – 11 Dec 04:36), usually with two jobs sharing the GPU. TTA alone took 6.8 h. Ensembles and the expert-agreement analysis run on CPU in minutes. |
| **Total** | **about 46 h of GPU time**: about 24 h for the study, spread over 5 working days between 27 Nov and 9 Dec, and about 22 h for the best-model campaign (9–11 Dec). The gaps were host reboots, one shutdown, and one overnight stop after the first Midnight launch failed (§5). |

**Outputs:**
- `reports/generated/mitoguard_gpu/` contains:
  - per-run JSON results (`experiments/lora_phikon_v2/runs/`; follow-ups in `experiments/lora_phikon_v2_all/` and `experiments/lora_midnight/`, each with its paired contrasts `contrast_vs_*.json`)
  - aggregates and statistics (`ablation_results.json`), `final.json` and `loto.json`
  - `results_tables.md` and figures
  - `final_test_predictions.csv` and the viewer JSON
- `reports/GPU_RUN_LOG.md` is the dated milestone log.
- Not committed: model weights (`models/mitoguard_gpu/`) and caches (`data/processed/mitoguard_gpu/`).
