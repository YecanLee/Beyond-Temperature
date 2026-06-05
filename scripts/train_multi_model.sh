#!/bin/bash
#
# Multi-model hyperfitting study (architectural generalizability, paper Section 2.2).
# Trains and evaluates hyperfitting across several base model families.
# Run from the repository root (the directory containing `beyond_temperature/`).
#
set -e

# Format: "model_name|short_name|batch_size"
MODELS=(
    "Qwen/Qwen2.5-1.5B|qwen2.5_1.5b|8"
    "google/gemma-2-2b|gemma2_2b|1"
    "meta-llama/Llama-3.2-3B|llama3.2_3b|1"
)

NUM_SAMPLES=2000
NUM_EPOCHS=260
LR=1e-6

for entry in "${MODELS[@]}"; do
    IFS='|' read -r model_name short_name batch_size <<< "$entry"
    save_dir="./checkpoints/${short_name}_hyperfitted"
    results_dir="./results/${short_name}"

    echo "============================================================"
    echo "Hyperfitting ${model_name} (batch=${batch_size})"
    echo "============================================================"
    python -m beyond_temperature.cli train \
        --model "$model_name" --save_dir "$save_dir" \
        --num_samples "$NUM_SAMPLES" --num_epochs "$NUM_EPOCHS" \
        --learning_rate "$LR" --batch_size "$batch_size" || {
            echo "Training failed for ${model_name}, skipping."; continue; }

    python -m beyond_temperature.cli mechanism \
        --original_model "$model_name" --hyperfitted_model "${save_dir}/final" \
        --output_dir "$results_dir" --num_eval_samples 100 || {
            echo "Experiments failed for ${model_name}."; continue; }

    echo "Done: ${short_name} -> ${results_dir}"
done
