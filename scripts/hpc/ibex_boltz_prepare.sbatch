#!/bin/bash
#SBATCH --job-name=retro-boltz-prep
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/boltz-prepare-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/boltz/tmp/$SLURM_JOB_ID"
export PIXI_CACHE_DIR="$ROOT/outputs/cache/pixi-boltz"
export XDG_CACHE_HOME="$ROOT/outputs/cache/boltz"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" outputs/envs/boltz2
cp configs/environments/boltz2-pixi.toml outputs/envs/boltz2/pixi.toml
outputs/tools/pixi install --manifest-path outputs/envs/boltz2/pixi.toml
PY="$ROOT/outputs/envs/boltz2/.pixi/envs/default/bin/python"
"$PY" scripts/boltz_environment_audit.py --output "outputs/envs/boltz2/environment-$SLURM_JOB_ID.json"
