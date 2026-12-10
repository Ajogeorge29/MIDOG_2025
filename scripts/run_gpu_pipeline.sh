#!/usr/bin/env bash
# GPU-scale MitoGuard execution on one 24 GB GPU (RTX A5000 reference machine).
#
# Usage:  MITOGUARD_DECODED=/fast/nvme/decoded_rgb scripts/run_gpu_pipeline.sh
#
# Every stage is resumable: re-running skips finished folds, variants and seeds.
# Outputs go to separate "*_gpu" locations so the laptop-scale run is never overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
export MITOGUARD_DECODED="${MITOGUARD_DECODED:-$ROOT/data/interim/decoded_rgb}"  # put on NVMe/SSD
export MITOGUARD_WORK="${MITOGUARD_WORK:-$ROOT/data/processed/mitoguard_gpu}"
export MITOGUARD_MODELS="${MITOGUARD_MODELS:-$ROOT/models/mitoguard_gpu}"
export MITOGUARD_OUT="${MITOGUARD_OUT:-$ROOT/reports/generated/mitoguard_gpu}"
export MITOGUARD_CROP_PX="${MITOGUARD_CROP_PX:-224}"
BACKBONE="${BACKBONE:-}"   # chosen by the probe if empty

# Gate A: decode ROIs once (~52 GB RGB), TIFF inventory, registry + frozen split check.
"$PY" -c "from midog2025.mitoguard.common import decode_all_tiffs as d; print('decoded', d(3))"
"$PY" -c "
from midog2025.audit import inspect_tiff_directory
from midog2025.paths import DATA_ROOT, REPORT_ROOT
inspect_tiff_directory(DATA_ROOT / 'track1' / 'images').to_csv(REPORT_ROOT / 'track1_tiff_inventory.csv', index=False)"
"$PY" -m midog2025.mitoguard.registry
git diff --exit-code -- splits/mitoguard_split_v1.csv  # the frozen split must be reproduced exactly

# A10 at scale: frozen linear probes of six encoders on annotated objects.
"$PY" -m midog2025.mitoguard.gpu_probe
if [ -z "$BACKBONE" ]; then
  BACKBONE="$("$PY" -c "import json,os; print(json.load(open(os.environ['MITOGUARD_OUT'] + '/experiments/gpu_backbone_probe.json'))['_selection']['ranking'][0])")"
fi
echo "Selected encoder: $BACKBONE"

# Gate B: full-resolution detector, 5-fold out-of-fold proposals + test ensemble.
"$PY" -m midog2025.mitoguard.gpu_detector

# Candidates (proposal floor = validation recall >= 0.95) and frozen embeddings.
FLOOR="$("$PY" -c "import json,os; print(json.load(open(os.environ['MITOGUARD_OUT'] + '/gateB_detector_metrics.json'))['proposal_threshold'])")"
"$PY" -m midog2025.mitoguard.features --build-candidates "$FLOOR" --views none
"$PY" -m midog2025.mitoguard.features --subset annotation --backbone "$BACKBONE" --views local,context --workers 12 --batch 128
"$PY" -m midog2025.mitoguard.features --subset proposal --backbone "$BACKBONE" --views local,context --workers 12 --batch 128

# Gates C-F: LoRA end-to-end variants (3 seeds), statistics, final model, LOTO.
# Primary family: LoRA on the MLP projections of every block (--lora-scope mlp, the default).
"$PY" -m midog2025.mitoguard.gpu_lora --backbone "$BACKBONE" --lora-scope mlp --stage variants
"$PY" -m midog2025.mitoguard.gpu_lora --backbone "$BACKBONE" --lora-scope mlp --stage finalise
"$PY" -m midog2025.mitoguard.gpu_lora --backbone "$BACKBONE" --lora-scope mlp --stage loto

# Follow-ups of the validation-selected final configuration:
# adapter placement (attention + MLP, 3 seeds) and encoder scale under adaptation (Midnight ViT-g, 3 seeds;
# gradient checkpointing keeps batch 64 within 24 GB).
FINAL="$("$PY" -c "import json,os; print(json.load(open(os.environ['MITOGUARD_OUT'] + '/experiments/lora_$BACKBONE/ablation_results.json'))['_final_model']['name'])")"
"$PY" -m midog2025.mitoguard.gpu_lora --backbone "$BACKBONE" --lora-scope all --variants "$FINAL" --seeds 0,1,2 --stage variants
"$PY" -m midog2025.mitoguard.features --subset annotation --backbone midnight --views context --workers 12 --batch 64
"$PY" -m midog2025.mitoguard.features --subset proposal --backbone midnight --views local,context --workers 12 --batch 64
"$PY" -m midog2025.mitoguard.gpu_lora --backbone midnight --lora-scope mlp --grad-checkpoint --variants "$FINAL" --seeds 0,1,2 --stage variants
# Paired specimen-level contrasts (CPU): each follow-up against the primary family, and Midnight also against
# the attention + MLP Phikon-v2 runs.
"$PY" -m midog2025.mitoguard.gpu_lora --backbone "$BACKBONE" --lora-scope all --stage compare --variants "$FINAL" --seeds 0,1,2
"$PY" -m midog2025.mitoguard.gpu_lora --backbone midnight --lora-scope mlp --stage compare --variants "$FINAL" --seeds 0,1,2 --against "lora_$BACKBONE"
"$PY" -m midog2025.mitoguard.gpu_lora --backbone midnight --lora-scope mlp --stage compare --variants "$FINAL" --seeds 0,1,2 --against "lora_${BACKBONE}_all"

# Best-model campaign (report §3.10). Run at most two GPU jobs at a time (three exhausted 24 GB).
# Midnight with attention + MLP adapters; DINOv3 ViT-H+/16 with attention + MLP adapters, trained on the majority
# label and on the experts' vote fractions (--soft-labels); paired contrasts on CPU.
"$PY" -m midog2025.mitoguard.gpu_lora --backbone midnight --lora-scope all --grad-checkpoint --variants "$FINAL" --seeds 0,1,2 --stage variants
"$PY" -m midog2025.mitoguard.features --subset annotation --backbone dinov3_vith16plus --views context --workers 8 --batch 64
"$PY" -m midog2025.mitoguard.features --subset proposal --backbone dinov3_vith16plus --views local,context --workers 8 --batch 64
"$PY" -m midog2025.mitoguard.gpu_lora --backbone dinov3_vith16plus --lora-scope all --grad-checkpoint --variants "$FINAL" --seeds 0,1,2 --stage variants
"$PY" -m midog2025.mitoguard.gpu_lora --backbone dinov3_vith16plus --lora-scope all --soft-labels --grad-checkpoint --variants "$FINAL" --seeds 0,1,2 --stage variants
for against in lora_midnight "lora_${BACKBONE}_all"; do
  "$PY" -m midog2025.mitoguard.gpu_lora --backbone midnight --lora-scope all --stage compare --variants "$FINAL" --seeds 0,1,2 --against "$against"
done
for against in "lora_${BACKBONE}_all" lora_midnight lora_midnight_all; do
  "$PY" -m midog2025.mitoguard.gpu_lora --backbone dinov3_vith16plus --lora-scope all --stage compare --variants "$FINAL" --seeds 0,1,2 --against "$against"
done
"$PY" -m midog2025.mitoguard.gpu_lora --backbone dinov3_vith16plus --lora-scope all --soft-labels --stage compare --variants "$FINAL" --seeds 0,1,2 --against lora_dinov3_vith16plus_all
# 8-way dihedral test-time augmentation of the saved models, then the declared logit ensembles (validation-selected)
# and agreement with the individual experts.
"$PY" -m midog2025.mitoguard.gpu_tta --backbone "$BACKBONE" --lora-scope all
"$PY" -m midog2025.mitoguard.gpu_tta --backbone midnight --lora-scope all
"$PY" -m midog2025.mitoguard.gpu_tta --backbone dinov3_vith16plus --lora-scope all
"$PY" -m midog2025.mitoguard.gpu_tta --backbone dinov3_vith16plus --lora-scope all --soft-labels
"$PY" -m midog2025.mitoguard.gpu_ensemble
"$PY" -m midog2025.mitoguard.human_ceiling --models "lora_midnight/${FINAL}__seed0,ensembles/dinov3h_x3,ensembles/dinov3h_soft_x3"

# Frozen large-encoder suite with the laptop run's own experiment code (cheap heads).
"$PY" -m midog2025.mitoguard.experiments --backbone "$BACKBONE" --stage core
"$PY" -m midog2025.mitoguard.experiments --backbone "$BACKBONE" --stage followups

# Report: tables, figures, and the GPU-vs-laptop comparison.
"$PY" -m midog2025.mitoguard.gpu_report
