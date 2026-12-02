#!/bin/bash
#SBATCH --job-name=retro-gen-load
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:10:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/generator-loader-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/generator-deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$ROOT/work/tmp"
mkdir -p "$TMPDIR"
date -u +'%Y-%m-%dT%H:%M:%SZ'
sha256sum src/retro_gan/models/generator.py src/retro_gan/models/generator_data.py scripts/generator_loader_smoke.py
/home/hohndor/pixi-envs/gspa-glm/.pixi/envs/default/bin/python scripts/generator_loader_smoke.py \
  --checkpoint checkpoints/rnatranslator --output "outputs/generator-loader-$SLURM_JOB_ID"
