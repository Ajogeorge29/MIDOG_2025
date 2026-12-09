# MitoGuard GPU-scale run — progress log

Execution of `MitoGuard_Final_Research_Methodology.md` (v2.0) at GPU scale, continuing the
laptop-scale run reported in `MitoGuard_Execution_Report.md`. Same frozen split
(`splits/mitoguard_split_v1.csv`: 300 train / 77 validation / 50 calibration / 76 test ROIs),
same evaluator, threshold rules and statistics; larger, adapted encoders and a full-resolution
detector.

**Hardware:** 1 × NVIDIA RTX A5000 (24 GB, Ampere, bf16), 16 CPU cores, 62 GB RAM.
Raw data on a 7,200 rpm HDD; decoded ROIs memory-mapped from NVMe.

| Date (UTC) | Milestone | Notes |
|---|---|---|
| 2026-11-27 | Branch `mitoguard-gpu` created from `mitoguard-execution` | GPU modules: `gpu_detector.py`, `gpu_probe.py`, `gpu_lora.py`; output namespace `reports/generated/mitoguard_gpu/` |
| 2026-11-27 | Environment + Gate A | PyTorch 2.15 / CUDA 13.2 venv; bf16 matmul 75.5 TFLOPS. All 503 ROIs decoded to RGB memmaps on NVMe (byte-identical to TIFF decode). Registry rebuilt; frozen split reproduced for all 503 ROIs (partition, domain, size identical; mpp differs only at 1e-17). 5-fold dev assignment frozen in `splits/mitoguard_gpu_dev_folds_v1.csv` (427 dev ROIs; test fold −1). |
| 2026-11-27 | Detector smoke test | ConvNeXt-S FPN, 512 px tiles at 0.25 µm/px, batch 24: ~75 tiles/s steady state, 13.8 GiB. Budget set to 7,000 steps/fold. |
| 2026-11-27 | A10 at scale: encoder probes | Frozen linear probes, 224 px local crops, train → validation selection. Validation composite ranking: Midnight (verification AUROC 0.915) > DINOv3-H+ > Phikon-v2 > DINOv3-L > Lunit-S > DINOv3-S. LoRA family run on Phikon-v2 (best ViT-L-sized encoder; Midnight/H+ cost 3–4× per LoRA run); Midnight and Phikon-v2 also run through the frozen-feature suite. |
| 2026-11-27 | Gate B: 5-fold detector | 5 × 7,000 steps (36–48 min/fold). Test F1 **0.835** (P 0.849, R 0.823) vs laptop 0.636; validation 0.842. Proposal floor 0.15 keeps test recall 0.948 with 2,554 proposals (laptop: 19,597). Point-NMS not needed (heatmap peak suppression suffices). |
| 2026-11-30 | Frozen large-encoder suites (CPU) | Full laptop ablation suite (A1–A12, A7–A9, calibration, context swap) on frozen Midnight and Phikon-v2 embeddings with the new proposals: detection F1 0.81–0.84, joint AMF F1 0.26–0.32, oracle subtype BA 0.61–0.66. Primary hypotheses still unsupported (Holm p = 1.0). |
| 2026-11-30 | LoRA family started | Phikon-v2, rank 16, 6 epochs. First model (A1 cascade, seed 0): detection F1 0.842, joint AMF F1 **0.508**, oracle subtype BA **0.819**, AUROC 0.901. |
| 2026-11-30 → 12-07 | Interrupted | Host reboots (30 Nov 12:11; 7 Dec 11:03, 11:17) stopped the LoRA chain; GPU idle in between. Chain resumed 7 Dec 12:19 from the next unfinished (variant, seed). |
| 2026-12-07 | LoRA seeds 0–1 complete | 14 of 21 models (7 variants × seeds 0, 1). Interim means: detection F1 0.82–0.84, joint AMF F1 0.50–0.52, oracle subtype BA 0.80–0.83, AUROC 0.89–0.90; FP at matched recall 126–164 (laptop 1,940–2,909). Interim primary contrasts: none significant after Holm. Host shut down 7 Dec 17:29 during seed 2. |
| 2026-12-08 | Resumed | Ubuntu auto-upgraded NVIDIA userspace libraries to 595.112 after boot while the kernel module is 595.99: `nvidia-smi` fails until the next reboot, CUDA compute verified working. Chain resumed at seed 2; order changed to secure seed 2 → final model/calibration → LOTO seed 0 → LOTO seeds 1–2 → exploratory Midnight LoRA. |
| 2026-12-08 | LoRA family complete (21 models), final model, LOTO | 3-seed means: detection F1 0.822–0.840, joint AMF F1 0.505–0.512, oracle subtype BA 0.805–0.827, AUROC 0.888–0.904. Validation rule selects `ctx_gate_drop50`. Primary contrasts, Holm-adjusted: A2 1.00, A3 1.00, A5 0.26, A6 0.083 (unadjusted 0.017), A12 1.00. Seed ensemble of the final configuration: detection F1 0.830, joint AMF F1 0.501, oracle BA 0.848, AUROC 0.911. LOTO (3 seeds): mean held-out BA 0.760 (laptop frozen 0.597). |
| 2026-12-09 | Adapter-placement finding | The exploratory Midnight LoRA stopped at start: transformers 5.x names Dinov2 attention and SwiGLU projections `q_proj/k_proj/v_proj/o_proj` and `gate_proj/up_proj/down_proj`, which the adapter target list did not include. Consequence for the reported Phikon-v2 family: LoRA sat on the MLP projections only (fc1, fc2 of all 24 blocks; 48 of 144 linears; 5.36 M trainable parameters with the head), not on attention. Made explicit as `--lora-scope mlp` (default; reproduces the reported models) vs `--lora-scope all`; unit tests cover both namings. Follow-ups launched: Phikon-v2 attention + MLP LoRA of the final configuration (3 seeds) and Midnight ViT-g MLP-LoRA (1 seed; gradient checkpointing, batch 64 in 9.4 GiB). |
