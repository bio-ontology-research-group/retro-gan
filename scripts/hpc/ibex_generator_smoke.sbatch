#!/bin/bash
#SBATCH --job-name=retro-gen-cpu-check
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/generator-loader-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/generator-deps"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$ROOT/work/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
date -u +'%Y-%m-%dT%H:%M:%SZ'
sha256sum src/retro_gan/models/generator.py src/retro_gan/models/generator_data.py scripts/generator_loader_smoke.py
/ibex/scratch/projects/c2014/rob/miniconda3/envs/esmfold_hf/bin/python \
  scripts/generator_loader_smoke.py --checkpoint checkpoints/rnatranslator \
  --output "outputs/generator-loader-$SLURM_JOB_ID"
