#!/bin/bash
#SBATCH --job-name=retro-ligandmpnn-prepare
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/ligandmpnn-prepare-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/ligandmpnn/tmp/$SLURM_JOB_ID"
export PIP_CACHE_DIR="$TMPDIR/pip-cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
OVERLAY="$ROOT/outputs/envs/ligandmpnn-parser-v1"
PY="$ROOT/outputs/envs/boltz2-offline-v1/.pixi/envs/default/bin/python"
mkdir -p "$TMPDIR" "$OVERLAY"
test ! -e "$OVERLAY/install.json"
"$PY" -m pip install --no-deps --no-build-isolation --target "$OVERLAY" \
 --report "$OVERLAY/install.json" \
 'ProDy==2.6.1' 'pyparsing==3.1.1' 'ml-collections==0.1.1' 'absl-py==2.1.0' 'contextlib2==21.6.0'
export PYTHONPATH="$OVERLAY"
"$PY" scripts/audit_ligandmpnn_install.py \
 --source outputs/tools/ligandmpnn-26ec57ac --bundle checkpoints/joint-codesign/ligandmpnn \
 --output "$OVERLAY/cpu-verification-$SLURM_JOB_ID.json"
"$PY" -m pip freeze > "$OVERLAY/resolved-packages-$SLURM_JOB_ID.txt"
