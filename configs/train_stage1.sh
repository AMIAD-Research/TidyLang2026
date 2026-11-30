#!/bin/bash
# Stage 1 of the training recipe (Section IV-B of the paper): fixed 3-second
# segments, higher learning rate. Edit DATASET_ROOTS / SSL_MODEL for your setup.
#
# Usage: bash configs/train_stage1.sh [gpu_id] [batch_size] [num_epochs]
set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"

DATASET_ROOTS="/path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev"
SSL_MODEL="microsoft/wavlm-large"  # or facebook/mms-1b, facebook/wav2vec2-xls-r-300m, ...

GPU_ID=${1:-0}
BATCH_SIZE=${2:-70}
NUM_EPOCHS=${3:-15}

python "$SCRIPT_DIR/scripts/train.py" \
  --unified_manifest "$SCRIPT_DIR/data/manifests/training_manifest.txt" \
  --dataset_roots $DATASET_ROOTS \
  --out_dir "$SCRIPT_DIR/checkpoints/stage1" \
  --ssl_model "$SSL_MODEL" \
  --stage 1 --segment_seconds 3.0 \
  --batch_size "$BATCH_SIZE" --num_epochs "$NUM_EPOCHS" \
  --learning_rate 1e-4 --adam_beta1 0.90 --adam_beta2 0.98 --adam_eps 1e-8 --weight_decay 2e-6 \
  --gpu "$GPU_ID" --resume
