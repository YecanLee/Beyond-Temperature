#!/bin/bash
#
# Run the Section 6 validation suite: decoding baselines / sweeps / complementarity /
# teacher-forcing rank shift / qualitative examples / layer replacement, plus the
# cross-domain MAUVE corpora.
# Run from the repository root (the directory containing `beyond_temperature/`).
#
# Usage: run_section6_validation.sh ORIGINAL_MODEL HYPERFITTED_MODEL [OUTPUT_DIR]
#
set -e

ORIGINAL="${1:?usage: run_section6_validation.sh ORIGINAL HYPERFITTED [OUTPUT_DIR]}"
HYPERFITTED="${2:?usage: run_section6_validation.sh ORIGINAL HYPERFITTED [OUTPUT_DIR]}"
OUTPUT_DIR="${3:-./results/section6}"

# Decoding baselines, temperature sweep, extended metrics, complementarity,
# teacher-forcing rank shift, qualitative examples, layer replacement.
python -m beyond_temperature.cli section6 \
    --original_model "$ORIGINAL" \
    --hyperfitted_model "$HYPERFITTED" \
    --output_dir "$OUTPUT_DIR"

# Cross-domain readable samples + MAUVE corpora (then score with mauve_utils).
python -m beyond_temperature.experiments.cross_domain \
    --original_model "$ORIGINAL" \
    --hyperfitted_model "$HYPERFITTED" \
    --output_dir "$OUTPUT_DIR"

echo "Section 6 validation written to ${OUTPUT_DIR}"
echo "Score MAUVE corpora with: python -m beyond_temperature.mauve_utils score-domains --results_root <dir>"
