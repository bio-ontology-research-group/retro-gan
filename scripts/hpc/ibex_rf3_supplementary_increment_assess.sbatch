#!/bin/bash
#SBATCH --job-name=retro-rf3-supp45-assess
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rf3-supp45-assess-%j.log
# Submit with afterany on the entire reviewed supplementary GPU array.
set -euo pipefail
cd /ibex/scratch/projects/c2014/retro-gan
CONFIG=${1:?Exact reviewed assessment configuration}
CONFIG_SHA=${2:?Exact reviewed assessment configuration digest}
SNAPSHOT_SHA=${3:?Exact reviewed assessment source manifest digest}
SNAPSHOT="$PWD/${4:?Exact reviewed assessment source snapshot}"
OUTPUT=${5:?Exact reviewed assessment output directory}
(cd "$SNAPSHOT" && printf '%s  SHA256SUMS\n' "$SNAPSHOT_SHA" | sha256sum --strict --check && sha256sum --strict --check SHA256SUMS)
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SNAPSHOT/src:$PWD/outputs/envs/rf3-structure-deps"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TMPDIR="$PWD/work/rf3-supp45-assess/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
PY=outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python
/usr/bin/time -v -o "$TMPDIR/resource-time.txt" "$PY" \
  "$SNAPSHOT/scripts/hpc/assess_supplementary_rf3_panel.py" --config "$CONFIG" --config-sha256 "$CONFIG_SHA" \
  --output "$OUTPUT"
