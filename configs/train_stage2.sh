#!/bin/bash
# Stage 2 
set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"

DATASET_ROOTS="/path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev"
SSL_MODEL="microsoft/wavlm-large"

GPU_ID=${1:-0}
BATCH_SIZE=${2:-70}
NUM_EPOCHS=${3:-10}

python "$SCRIPT_DIR/scripts/train.py" \
  --unified_manifest "$SCRIPT_DIR/data/manifests/training_manifest.txt" \
  --dataset_roots $DATASET_ROOTS \
  --out_dir "$SCRIPT_DIR/checkpoints/stage2" \
  --ssl_model "$SSL_MODEL" \
  --stage 2 --segment_seconds_min 1.0 --segment_seconds_max 10.0 \
  --init_checkpoint "$SCRIPT_DIR/checkpoints/stage1/best_checkpoint.pt" \
  --batch_size "$BATCH_SIZE" --num_epochs "$NUM_EPOCHS" \
  --learning_rate 1e-5 --adam_beta1 0.90 --adam_beta2 0.98 --adam_eps 1e-8 --weight_decay 2e-6 \
  --gpu "$GPU_ID" --resume
