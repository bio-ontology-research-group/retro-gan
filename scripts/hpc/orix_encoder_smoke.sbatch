#!/bin/bash
#SBATCH --job-name=retro-enc-load
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=00:15:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/encoder-loader-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export TMPDIR="$ROOT/work/tmp"
mkdir -p "$TMPDIR"
/home/hohndor/pixi-envs/gspa-glm/.pixi/envs/default/bin/python scripts/encoder_loader_smoke.py
