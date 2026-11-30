#!/bin/bash
# Example end-to-end scoring pipeline: fit all three backends on the trained
# model, then evaluate both challenge tasks (Table II of the paper).
#
# Usage: bash configs/fit_and_evaluate.sh [gpu_id]
set -euo pipefail
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"

CKPT="$SCRIPT_DIR/checkpoints/stage2"
DATASET_ROOTS="/path/to/TidyVoiceX_Train /path/to/TidyVoiceX_Dev"
GPU_ID=${1:-0}

# ---- Task 1: closed-set identification (cosine backend: free, uses the trained classifier) ----
python "$SCRIPT_DIR/scripts/evaluate_task1.py" \
  --checkpoint_dir "$CKPT" --dataset_roots $DATASET_ROOTS \
  --manifest_file "$SCRIPT_DIR/data/manifests/training_manifest.txt" --split_flag 2 \
  --backend cosine --gpu "$GPU_ID"

# ---- Fit PLDA background on the training languages, use it for both tasks ----
python "$SCRIPT_DIR/scripts/fit_backend.py" \
  --checkpoint_dir "$CKPT" --dataset_roots $DATASET_ROOTS --backend plda \
  --manifest_file "$SCRIPT_DIR/data/manifests/training_manifest.txt" \
  --output "$SCRIPT_DIR/checkpoints/plda_background.pkl" --gpu "$GPU_ID"

python "$SCRIPT_DIR/scripts/evaluate_task1.py" \
  --checkpoint_dir "$CKPT" --dataset_roots $DATASET_ROOTS \
  --manifest_file "$SCRIPT_DIR/data/manifests/training_manifest.txt" --split_flag 2 \
  --backend plda --backend_path "$SCRIPT_DIR/checkpoints/plda_background.pkl" --gpu "$GPU_ID"

# ---- Task 2: enroll the 5 unseen dev languages into the same PLDA background, then score trials ----
python "$SCRIPT_DIR/scripts/fit_backend.py" \
  --checkpoint_dir "$CKPT" --dataset_roots $DATASET_ROOTS --backend plda \
  --enrollment_manifest "$SCRIPT_DIR/data/trials/enrollment_manifest.tsv" \
  --init_backend "$SCRIPT_DIR/checkpoints/plda_background.pkl" \
  --output "$SCRIPT_DIR/checkpoints/plda_dev_enrolled.pkl" --gpu "$GPU_ID"

python "$SCRIPT_DIR/scripts/evaluate_task2.py" \
  --checkpoint_dir "$CKPT" --dataset_roots $DATASET_ROOTS \
  --trials_file "$SCRIPT_DIR/data/trials/trials_Dev.txt" \
  --backend plda --backend_path "$SCRIPT_DIR/checkpoints/plda_dev_enrolled.pkl" --gpu "$GPU_ID"
