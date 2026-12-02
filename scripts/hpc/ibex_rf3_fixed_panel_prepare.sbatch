#!/bin/bash
#SBATCH --job-name=retro-rf3-fixed-panel-inputs
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rf3-fixed-panel-inputs-%j.log
set -euo pipefail
cd /ibex/scratch/projects/c2014/retro-gan
MANIFEST=${1:?Versioned manifest path required}
MANIFEST_SHA=${2:?Reviewed manifest SHA required}
SNAPSHOT_SHA=${3:?Reviewed source snapshot SHA required}
SNAPSHOT=${4:-outputs/source/rf3-fixed104-preparation-v1}
(cd "$SNAPSHOT" && printf '%s  SHA256SUMS\n' "$SNAPSHOT_SHA" | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
printf '%s  %s\n' "$MANIFEST_SHA" "$MANIFEST" | sha256sum --quiet -c -
export PYTHONPATH="$PWD/$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TMPDIR="$PWD/work/rf3-fixed-panel-inputs/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
unset LOCAL_MSA_DIRS || true
PY=outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python
"$PY" "$SNAPSHOT/scripts/prepare_joint_rf3_panel.py" prepare --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA" --receipt "$(dirname "$MANIFEST")/native_preparation.json"
