#!/bin/bash
#
# Full-SFT hyperfitting of the primary model (TinyLlama-1.1B), paper Section 2.1.
# Run from the repository root (the directory containing `beyond_temperature/`).
#
set -e

MODEL="${1:-TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T}"
SAVE_DIR="${2:-./checkpoints/hyperfitted_tinyllama}"

python -m beyond_temperature.cli train \
    --model "$MODEL" \
    --save_dir "$SAVE_DIR" \
    --num_samples 2000 \
    --sequence_length 256 \
    --num_epochs 260 \
    --learning_rate 1e-6 \
    --batch_size 8

echo "Hyperfitting complete. Final model: ${SAVE_DIR}/final"
