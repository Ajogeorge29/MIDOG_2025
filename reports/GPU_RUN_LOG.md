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
