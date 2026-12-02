#!/usr/bin/env bash
# Run from the repository root, after main-validation model selection completes.
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo 'Usage: PYTHON=<approved main-model Python> bash scripts/evaluate_external_selected.sh <validation-selection.json> <new-output-directory>' >&2
  exit 2
fi
: "${PYTHON:?Set PYTHON to the approved main-model Python executable}"
export PYTHONPATH="outputs/generator-deps:src${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" -m retro_gan.models.external_evaluation evaluate \
  --external-prepared data/benchmark/buffington_external_tokenized_v1 \
  --training-prepared data/benchmark/full5518_tokenized_v1 \
  --checkpoint checkpoints/rnatranslator \
  --selection "$1" --condition protein --output "$2" \
  --device cpu --threads 8 --batch-size 16
