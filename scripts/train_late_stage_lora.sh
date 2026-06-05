#!/bin/bash
#
# Late-Stage LoRA (paper Section 5): adapt only the final 5 transformer layers.
# Run from the repository root (the directory containing `beyond_temperature/`).
#
# Usage: train_late_stage_lora.sh [MODEL] [SAVE_DIR]
#
set -e

MODEL="${1:-TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T}"
SAVE_DIR="${2:-./checkpoints/late_stage_lora}"

python -m beyond_temperature.cli train \
    --model "$MODEL" \
    --save_dir "$SAVE_DIR" \
    --num_samples 2000 \
    --num_epochs 260 \
    --learning_rate 1e-6 \
    --batch_size 8 \
    --use_lora \
    --lora_target_layers last5

echo "Late-Stage LoRA training complete. Adapter: ${SAVE_DIR}/final"
