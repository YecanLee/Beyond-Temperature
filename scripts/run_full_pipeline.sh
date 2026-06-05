#!/bin/bash
#
# End-to-end pipeline for TinyLlama: hyperfit -> mechanism experiments -> figures.
# Run from the repository root (the directory containing `beyond_temperature/`).
#
set -e

MODEL="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
SAVE_DIR="./checkpoints/hyperfitted_tinyllama"
RESULTS_DIR="./results/tinyllama"

echo "[1/3] Hyperfitting ${MODEL}"
python -m beyond_temperature.cli train \
    --model "$MODEL" --save_dir "$SAVE_DIR" \
    --num_samples 2000 --num_epochs 260 --learning_rate 1e-6 --batch_size 8

echo "[2/3] Running mechanism experiments"
python -m beyond_temperature.cli mechanism \
    --original_model "$MODEL" --hyperfitted_model "${SAVE_DIR}/final" \
    --output_dir "$RESULTS_DIR" --num_eval_samples 100

echo "[3/3] Rendering figures"
python -m beyond_temperature.cli viz --results_dir "$RESULTS_DIR"

echo "Pipeline complete. Results in ${RESULTS_DIR}"
