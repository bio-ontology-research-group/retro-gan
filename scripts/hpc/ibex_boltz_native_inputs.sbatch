#!/bin/bash
#SBATCH --job-name=retro-boltz-native-input
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/boltz-native-inputs-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/boltz/tmp/$SLURM_JOB_ID"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH="$ROOT/src"
mkdir -p "$TMPDIR"
PY="$ROOT/outputs/envs/boltz2-offline-v1/.pixi/envs/default/bin/python"
"$PY" scripts/run_boltz_panel.py --phase prepare --native-controls \
 --manifest data/structure_reference/transfer_panel_v1/manifest.json \
 --cache checkpoints/boltz2 --output outputs/joint-boltz-native-controls-v1
