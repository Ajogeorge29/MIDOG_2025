# MitoGuard: execution report for the laptop-scale run

**Executes:** `MitoGuard_Final_Research_Methodology.md` v2.0, Gates A–F, ablations A0–A12
**Run date:** 15 November 2026 · **Hardware:** Intel Core Ultra 9 285H (16 cores, CPU only), 32 GB RAM
**Data:** MIDOG++ (503 released ROIs) + MIDOG 2025 Atypical Training Set (corrected Zenodo release)
**Status:** Research results on an internal specimen-disjoint test partition. These are not MIDOG 2025 leaderboard numbers, are not comparable to them, and support no clinical claim.

---

## 1. Bottom line

1. **The full pipeline ran end to end.** It covers data audit, detector, proposals, joint verifier/subtyper, calibration, selective review, and exported predictions. Every gate produced auditable output.
2. **None of the five preregistered primary hypotheses was supported** (all Holm-adjusted p = 1.0). Joint hierarchical learning matched the equal-capacity cascade but did not beat it: joint AMF F1 −0.010, 95% CI [−0.028, +0.006].
3. **The encoder was the largest single factor.** At equal capacity (ViT-S/16), the pathology-pretrained Lunit encoder beat natural-image DINOv3 by about 0.10 AUROC on mitosis-vs-mimic and 0.054 balanced accuracy on subtype (A10).
4. **Context adds a measurable shortcut risk.** Swapping in background context flips 13.9% of true mitoses to "reject" in the gated model. Context dropout of 0.5 cuts that to 9.0%.
5. **Domain shift dominates subtype performance.** Leave-one-tumour-out balanced accuracy is about 0.60 against 0.64 in-domain. None of focal loss, SupCon, balanced sampling, group DRO or stain augmentation moved it by more than 0.006.

Section 14 of the methodology sets a decision rule for this outcome: since the hierarchy does not beat the cascade, the paper should become a robustness and annotation-methodology study, not a superior-multitask-learning claim. The results here point that way. The one caveat is that this run used frozen ViT-S features; the rule should be re-checked with the large, adapted encoder that the plan specifies (§9).

## 2. What was run, gate by gate

| Gate | Status | Key evidence |
|---|---|---|
| A: data audit | **Passed** | 26,286 objects (11,937 mitoses, 14,349 imposters) in 503 ROIs; all 11,937 Track 2 labels matched to Track 1 objects (11,594 exact, 343 within 2 px); interior crop QC error 0.0 on 1,410 crops; 50 unreleased breast ROIs (151–200) excluded; 11 near-duplicate crop pairs cross partitions (listed) |
| B: independent baselines | Done | Detector test F1 0.636; subtype-only and cascade baselines (A0/A1) |
| C: joint baseline | Done, no benefit | A2/A3/A4/A12 at matched data, budget and seeds |
| D: context + hard negatives | Done, target not met | A5/A6/A7, context-swap diagnostic |
| E: optional improvements | Done, none retained | A8/A9 in-domain + leave-one-tumour-out; A10 encoders; LoRA |
| F: calibration + locked evaluation | Done | Temperature scaling on calibration partition; risk–coverage; test export |

**Split (image = specimen ROI, stratified by tumour × scanner):** 300 train / 77 validation / 50 calibration / 76 test. Frozen in `splits/mitoguard_split_v1.csv`.

**Threshold policy (preregistered):**
- Proposal floor: validation recall ≥ 0.95, giving 0.15.
- τ_M: maximises validation detection F1.
- τ_A: maximises validation joint AMF F1 given τ_M.
- Temperatures: fitted on the calibration partition only.
- Test numbers were computed once per variant and seed after these were fixed.

## 3. System as built

| Component | Methodology | This run (and why) |
|---|---|---|
| Proposal detector | YOLO-family or other competitive detector | CenterNet-style heatmap FCN, ImageNet ResNet18 + FPN-lite, 0.5 µm/px, whole-ROI inference (CPU budget) |
| Encoder | DINOv3 (H+) + LoRA | DINOv3 **ViT-S/16**, frozen; one LoRA run (rank 8, qkv/proj) |
| Pathology comparator (A10) | Pathology-pretrained encoder | Lunit DINO ViT-S/16 (same architecture and size) |
| Crops | Physical-scale local + context | 32 µm local and 96 µm context, both 128 px. A 224-px input was tested and gave +0.004 AUROC for 3× the compute, so it was dropped |
| Context fusion | Residual gate + context dropout | As specified: z_V = z_L + g ⊙ W_C z_C; subtype reads z_L |
| Loss | Masked hierarchical partial-label | As specified, plus coupled-NLL, masked flat-3, cascade, stop-gradient and adapter variants |
| Verification | p_M = P(M\|x) | **Score-aware**: logit p_M = head(z_V) + w·logit(detector score); amendment in §7 |

## 4. Results

All results are mean ± SD over seeds 0/1/2 on the 76 test ROIs (1,527 mitoses, 226 atypical) unless stated. Full tables: `reports/generated/mitoguard/results_tables.md`.

### 4.1 Detector (A0)

| Partition | F1 @ τ=0.5 | Precision | Recall | Recall @ proposal floor 0.15 |
|---|---:|---:|---:|---:|
| Validation | 0.689 | 0.778 | 0.618 | 0.959 |
| Test | 0.636 | 0.694 | 0.587 | 0.948 |

Test F1 by tumour ranges from 0.705 (canine mast cell tumour) down to 0.492 (canine lung) and **0.205 (human neuroendocrine tumour)**.

### 4.2 Primary hypotheses

Specimen-level paired bootstrap (2,000 resamples) with Holm correction.

| Contrast | Metric | Estimate | 95% CI | Holm p | Verdict |
|---|---|---:|---|---:|---|
| A2 joint hierarchy vs cascade | joint AMF F1 | −0.010 | [−0.028, +0.006] | 1.00 | Not supported |
| A3 hierarchy vs masked flat-3 | joint AMF F1 | +0.009 | [−0.014, +0.033] | 1.00 | Not supported. Flat-3 does have clearly worse detection F1 (0.590 vs 0.635) |
| A5 gate vs local-only | FP at matched val recall | +2 | [−205, +203] | 1.00 | Not supported |
| A6 context dropout vs gate | detection F1 | 0 | – | – | Not testable: the validation rule chose dropout = 0 (exploratory contrasts below) |
| A12 matched-capacity joint vs cascade | joint AMF F1 | −0.001 | [−0.021, +0.017] | 1.00 | Not supported |

Neither the masked hierarchical objective nor the residual context gate reached the planning targets: ≥3 pp joint AMF F1, and ≥15% fewer difficult-region FPs.

### 4.3 Main ablations (test, end to end)

| Variant | Params | Detection F1 | Joint AMF F1 | Oracle subtype BA | FP @ matched recall |
|---|---:|---|---|---|---:|
| A1 cascade (local) | 529k | 0.628 ± 0.008 | 0.228 ± 0.017 | 0.627 ± 0.011 | 2,349 |
| A2 joint hierarchy (local) | 265k | 0.635 ± 0.003 | 0.219 ± 0.024 | 0.635 ± 0.005 | 2,138 |
| A3 masked flat-3 | 265k | 0.590 ± 0.011 | 0.210 ± 0.030 | 0.632 ± 0.017 | 2,909 |
| A12 joint, matched width | 548k | 0.628 ± 0.005 | 0.228 ± 0.014 | 0.634 ± 0.002 | 2,317 |
| A5 context-only | 529k | 0.615 ± 0.006 | 0.209 ± 0.004 | 0.628 ± 0.002 | 2,084 |
| A5 residual gate (**final**, val-selected) | 726k | 0.624 ± 0.004 | **0.239 ± 0.015** | **0.641 ± 0.004** | 2,136 |
| A6 gate + context dropout 0.5 | 726k | 0.629 ± 0.003 | 0.229 ± 0.020 | 0.640 ± 0.014 | **1,940** |
| A7 no hard-negative mining | 726k | 0.632 ± 0.004 | 0.227 ± 0.003 | 0.635 ± 0.008 | 1,919 |
| A8 focal loss | 726k | **0.646 ± 0.002** | 0.236 ± 0.010 | 0.628 ± 0.011 | 2,121 |
| A9 group DRO | 726k | 0.629 ± 0.005 | 0.240 ± 0.021 | 0.636 ± 0.008 | 2,059 |

Final model vs cascade with the same context (secondary, unadjusted): +0.011 joint AMF F1, CI [−0.008, +0.027].

![Joint AMF F1 across ablations](reports/generated/mitoguard/figures/ablation_amf_f1.png)

### 4.4 Context: value and shortcut risk (H1)

- **Exploratory contrast:** context dropout 0.5 vs the plain gate gives **196 fewer test FPs** at the validation-matched threshold (CI 87–317; −9.2%). Test recall at that threshold was also slightly lower (0.763 vs 0.771), so part of the reduction is a recall trade, not a free gain. That is below the 15% target.
- **Context-swap diagnostic.** Each test object's context embedding was replaced with one from a different image (true mitoses only shown below):

| Model | Mean ΔpM, mitoses given background context | Mitoses flipped to reject | Mean gate value |
|---|---:|---:|---:|
| Concatenation | −0.074 | 15.9% | – |
| Residual gate | −0.068 | 13.9% | 0.28 |
| Gate + dropout 0.25 | −0.046 | 9.3% | 0.28 |
| Gate + dropout 0.5 | −0.039 | 9.0% | 0.27 |

The verifier learns a real "mitoses are not in background-looking tissue" prior. This is the shortcut the methodology warned about. Context dropout roughly halves the sensitivity at no measurable cost in detection F1. **Recommendation:** use context dropout ≥ 0.25 for any adverse-region deployment, even though the validation composite (which has no adverse-region term) did not select it.

**Proxy caveat:** MIDOG++ has no necrosis or inflammation masks. Difficult-region analysis used expert-labelled imposters ("mimic FPs") and mitoses with an imposter within 50 µm ("mimic-dense recall"). No variant changed mimic-dense recall beyond seed noise (0.75–0.80).

### 4.5 Hard-negative mining (A7)

Detector-mined negatives (ordinary, hard or context-stratified, equal budgets) did **not** help over training on annotated imposters alone. Detection F1 differences are all ≤ 0.008, with CIs spanning 0. With a frozen encoder the head has little capacity to exploit extra negatives; this needs re-testing with encoder adaptation.

### 4.6 Subtype generalisation (H2, H3): leave-one-tumour-out

| Setup (DINOv3) | Mean BA on held-out tumour | Worst BA (tumour) | Mean AUROC |
|---|---:|---:|---:|
| Weighted CE (ERM) | 0.597 | 0.570 (canine lymphoma) | 0.649 |
| Focal | 0.595 | 0.570 | 0.644 |
| SupCon (λ=0.2, memory bank) | 0.599 | 0.570 | 0.648 |
| Balanced domain sampling | 0.592 | 0.558 | 0.642 |
| Group DRO | 0.595 | 0.566 | 0.644 |
| Stain augmentation | 0.596 | 0.575 | 0.651 |

H2 (SupCon beats weighted CE on held-out domains by ≥2 pp) is **not supported** (+0.2 pp). H3 (stain perturbation and source balancing improve the worst domain) is **not supported**: the best worst-domain gain was +0.5 pp, from stain augmentation.

![Leave-one-tumour-out balanced accuracy](reports/generated/mitoguard/figures/loto_subtype_ba.png)

### 4.7 Encoder comparison (A10, equal capacity, frozen)

| Encoder | Mitosis-vs-imposter AUROC | Subtype BA (test) | Subtype AUROC | LOTO mean / worst BA |
|---|---|---|---|---|
| DINOv3 ViT-S/16 (natural images) | 0.716 ± 0.009 | 0.610 ± 0.019 | 0.657 ± 0.013 | 0.597 / 0.570 |
| Lunit DINO ViT-S/16 (pathology) | **0.816 ± 0.005** | **0.664 ± 0.006** | **0.712 ± 0.001** | **0.614** / 0.557 |

Both columns are oracle tasks on annotated objects, without detector scores. The pathology encoder is clearly better in-domain and on average across held-out tumours, but not on the worst one.

### 4.8 Encoder adaptation with LoRA (single seed)

LoRA was trained for 748 steps × 32 crops (43 min CPU). It started from the frozen final head with B = 0, so all change comes from adapting the encoder.

| Seed 0 | Detection F1 | Joint AMF F1 | Oracle subtype BA | Oracle subtype AUROC | Mitosis-vs-imposter AUROC |
|---|---:|---:|---:|---:|---:|
| Frozen encoder | 0.627 | 0.251 | 0.646 | 0.688 | 0.834 |
| + LoRA | 0.630 | 0.251 | 0.653 | **0.714** | 0.834 |

Adaptation improved subtype ranking (+0.026 AUROC) even with this tiny budget. End-to-end AMF F1 was unchanged. This is one seed, so it is indicative only.

### 4.9 Simulated subtype-label sparsity (exploratory)

| Labels kept | Cascade BA | Joint hierarchy BA | Final (gate) BA |
|---:|---:|---:|---:|
| 100% | 0.627 | 0.635 | 0.641 |
| 25% | 0.633 | 0.621 | 0.621 |
| 10% | **0.617** | 0.594 | 0.611 |

Contrary to the motivating intuition, sharing a trunk with verification did **not** help when subtype labels were scarce; the cascade degraded more gracefully.

### 4.10 Calibration and selective review (A11)

| Test, final model | Verification ECE | Verification Brier | Subtype ECE | Subtype Brier |
|---|---:|---:|---:|---:|
| Uncalibrated | 0.181 | 0.079 | 0.315 | 0.234 |
| Temperature-scaled (T_M = 0.41, T_A = 1.35) | **0.076** | **0.056** | 0.323 | 0.230 |

- **Verification:** temperature scaling fixes most of the miscalibration.
- **Subtype:** it cannot. The class-weighted loss shifts the base rate, so a single temperature leaves the bias in place. **Recommendation:** use Platt (intercept + slope) or prior correction for p_A.

Selective review on calibrated probabilities:

| Uncertainty band δ | Auto-decided | 3-class error among auto-decided | Referrals / mm² | AMF recall among auto-decided |
|---:|---:|---:|---:|---:|
| 0 | 100% | 6.4% | 0 | 0.314 |
| 0.05 | 97.6% | 5.2% | 3.1 | 0.261 |
| 0.10 | 95.2% | 4.1% | 6.2 | 0.181 |
| 0.20 | 91.2% | 2.7% | 11.3 | 0.053 |

Review referrals concentrate on atypical candidates. Error among auto-decided cases falls, but most AMFs move into the review queue. A review policy is therefore only acceptable if referred atypical candidates are always read by a pathologist; it must never be reported as automated AMF detection.

![Risk–coverage](reports/generated/mitoguard/figures/risk_coverage.png)

## 5. Final model on test, by tumour

| Tumour | Detection F1 | Joint AMF F1 | Oracle subtype BA | GT mitoses / AMF |
|---|---:|---:|---:|---:|
| Canine mast cell tumour | 0.655 | 0.343 | 0.643 | 88 / 25 |
| Human breast cancer | 0.695 | 0.278 | 0.602 | 338 / 72 |
| Human melanoma | 0.694 | 0.296 | 0.658 | 268 / 59 |
| Canine lymphoma | 0.623 | **0.018** | 0.591 | 391 / 33 |
| Canine soft-tissue sarcoma | 0.560 | 0.139 | **0.493** | 183 / 16 |
| Canine lung | 0.492 | 0.160 | 0.641 | 223 / 18 |
| Human neuroendocrine | **0.217** | 0.144 | 0.535 | 36 / 3 |

Sample sizes per tumour are small (3–72 AMFs). Read these as failure signals, not estimates.

## 6. Verdict against the methodology's questions

1. **Does masked hierarchical joint supervision improve end-to-end AMF detection over an equal-capacity cascade?** Not at this scale. The two are equivalent within ±0.02 F1, and the cascade is more robust under sparse labels.
2. **Does local + context gated verification reduce false positives in difficult regions without suppressing genuine mitoses?** Only weakly, and only with context dropout: about 9% fewer FPs with a small recall cost. Context also creates a measurable shortcut, which dropout reduces.
3. **Do morphology-aware contrastive training and stain perturbation improve subtype generalisation?** No. Effects were at most 0.5 pp on held-out tumours. The encoder choice (+5 pp BA in-domain) and encoder adaptation (+2.6 pp AUROC) matter far more.
4. **Can calibrated probabilities reduce automated errors at a measured review workload?** Yes for 3-class error (6.4% → 4.1% at 6.2 referrals/mm²). However, atypical cases are disproportionately referred, so AMF counting depends on human review.

## 7. Deviations, amendments and integrity notes

- **Score-aware verification (amendment, logged in `preregistration.json`).** The first core run had a score-blind verifier, which cut cascade detection F1 from the detector's 0.636 to 0.368. One test-partition result (`cascade_local`) was seen before the verifier was changed to add the detector logit. The change applies identically to every variant and favours none of the contrasts.
- **Head hyper-parameters** (z-scored inputs, dropout 0.3, weight decay 0.2, learning rate 5e-4) were chosen on validation only, before any test evaluation of the main ablations.
- **The A6 primary contrast became degenerate.** The preregistered validation rule selected dropout = 0. The dropout contrasts are reported as exploratory.
- **Detector scores for training objects are in-sample.** The detector was trained on the same training ROIs, so their scores are over-confident relative to test.
- **Leave-one-tumour-out covers the subtype and verification heads only.** The proposal detector itself was not retrained per fold.
- **Not executed** (compute, access, or out of scope for a laptop):
  - DINOv3-H+ / ViT-L encoders and multi-seed LoRA
  - YOLO-family detector
  - External datasets (AMi-Br, MITOS WSI CMC/CCMCT)
  - Hidden MIDOG 2025 test set and Grand Challenge Docker submission
  - Tissue-type masks for necrosis and inflammation
  - Multi-reader adjudication of mined negatives
- **GPU:** the Intel Arc iGPU was unusable because Windows Application Control blocks the PyTorch XPU DLLs. Everything ran on CPU.

## 8. Recommended next steps (in priority order)

1. **Switch the primary encoder to a pathology foundation model and adapt it.** A10 and LoRA are the only interventions with clear effects. Rerun A2/A5/A6 with LoRA on a GPU, 3 seeds.
2. **Make context dropout ≥ 0.25 the default** and add an adverse-region term to the validation objective, so the selection rule can see the shortcut risk.
3. **Fix subtype calibration** with Platt or prior correction before any review-workload claim.
4. **Target the failure domains:** human neuroendocrine (detector F1 0.22), canine lymphoma (joint AMF F1 0.02), and canine soft-tissue sarcoma (subtype BA 0.49).
5. **Validate externally** on AMi-Br, after removing its MIDOG 2021 overlap, and through the official Docker path, before any external comparison.
6. **Paper framing:** follow decision rule §14. Lead with the provenance-audited, specimen-disjoint benchmark, the context-shortcut diagnostic, and the encoder-dominance and domain-shift findings. Do not claim superior multitask learning.

## 9. Reproduce

```bash
python -m pip install -e ".[dev,mitoguard]"
python -m midog2025.mitoguard.registry                                   # Gate A
python -c "from midog2025.mitoguard.common import decode_compressed_tiffs as d; d()"
python -m midog2025.mitoguard.detector --steps 1500 --threads 6          # Gate B detector + proposals
python -m midog2025.mitoguard.features --build-candidates 0.15 --views none
python -m midog2025.mitoguard.features --subset annotation --views local,context,local_aug
python -m midog2025.mitoguard.features --subset proposal --views local,context
python -m midog2025.mitoguard.features --subset annotation --backbone lunit_vits16 --views local,context
python -m midog2025.mitoguard.experiments --stage annotation-only        # LOTO + A10
python -m midog2025.mitoguard.experiments --stage core                   # A1-A6, A12
python -m midog2025.mitoguard.experiments --stage followups              # A7-A9, A11, stats, export
python -m midog2025.mitoguard.experiments --stage sparsity
python -m midog2025.mitoguard.finetune                                   # LoRA
python -m midog2025.mitoguard.report                                     # tables + figures
```

**Wall-clock on this laptop:** about 6 h of active compute.

| Stage | Time |
|---|---|
| Detector training | 52 min |
| Whole-ROI inference (503 images) | 45 min |
| Embeddings (~290k crops) | 1 h 40 min |
| Ablations | 1 h 10 min |
| Sparsity | 1 h 45 min |
| LoRA | 46 min |

**Outputs:**
- `reports/generated/mitoguard/`: JSON results, `results_tables.md`, figures, `final_test_predictions.csv`, viewer JSON.
- `splits/`: frozen manifest.
- `data/processed/mitoguard/` and `models/mitoguard/`: caches and weights; not committed.
