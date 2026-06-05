#!/bin/bash
#
# Run the Section 3-4 mechanism experiments (Exp 1-4) and render figures.
# Run from the repository root (the directory containing `beyond_temperature/`).
#
# Usage: run_mechanism_experiments.sh ORIGINAL_MODEL HYPERFITTED_MODEL [OUTPUT_DIR]
#
set -e

ORIGINAL="${1:?usage: run_mechanism_experiments.sh ORIGINAL HYPERFITTED [OUTPUT_DIR]}"
HYPERFITTED="${2:?usage: run_mechanism_experiments.sh ORIGINAL HYPERFITTED [OUTPUT_DIR]}"
OUTPUT_DIR="${3:-./results}"

python -m beyond_temperature.cli mechanism \
    --original_model "$ORIGINAL" \
    --hyperfitted_model "$HYPERFITTED" \
    --output_dir "$OUTPUT_DIR" \
    --num_eval_samples 100

python -m beyond_temperature.cli viz --results_dir "$OUTPUT_DIR"

echo "Mechanism experiments + figures written to ${OUTPUT_DIR}"
