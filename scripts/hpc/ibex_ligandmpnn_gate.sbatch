#!/bin/bash
#SBATCH --job-name=retro-ligandmpnn-gate
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/ligandmpnn-gate-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/ligandmpnn/tmp/$SLURM_JOB_ID"
export PIP_CACHE_DIR="$TMPDIR/pip-cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
OVERLAY="$ROOT/outputs/envs/ligandmpnn-parser-py310-v1"
PY=/ibex/scratch/projects/c2014/rob/miniconda3/envs/esmfold_hf/bin/python
mkdir -p "$TMPDIR"
test -f "$OVERLAY/install-array.json"
test -f "$OVERLAY/install-parser.json"
test ! -e "$OVERLAY/install-six.json"
# ProDy2.4.1 uses pkg_resources, removed from newer setuptools releases.
if ! test -f "$OVERLAY/install-build-support.json"; then
 "$PY" -m pip install --no-deps --target "$OVERLAY" \
  --report "$OVERLAY/install-build-support.json" 'setuptools==75.8.0'
fi
"$PY" -m pip install --no-deps --target "$OVERLAY" \
 --report "$OVERLAY/install-six.json" 'six==1.16.0'
export PYTHONPATH="$OVERLAY"
"$PY" -m pip check
"$PY" scripts/audit_ligandmpnn_install.py \
 --source outputs/tools/ligandmpnn-26ec57ac --bundle checkpoints/joint-codesign/ligandmpnn \
 --environment-description 'Read-only esmfold_hf Python3.10/Torch2.5.1 plus original NumPy1.23.5,ProDy2.4.1,Bio1.79,SciPy1.12 parser overlay and setuptools75.8.0; compatibility gate only' \
 --output "$OVERLAY/cpu-verification-$SLURM_JOB_ID.json"
"$PY" -m pip freeze > "$OVERLAY/resolved-packages-$SLURM_JOB_ID.txt"
