#!/bin/bash
#SBATCH --job-name=retro-ligandmpnn-prepare
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/ligandmpnn-prepare-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/ligandmpnn/tmp/$SLURM_JOB_ID"
export PIP_CACHE_DIR="$TMPDIR/pip-cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
OVERLAY="$ROOT/outputs/envs/ligandmpnn-parser-py310-v1"
PY=/ibex/scratch/projects/c2014/rob/miniconda3/envs/esmfold_hf/bin/python
mkdir -p "$TMPDIR" "$OVERLAY"
test ! -e "$OVERLAY/install-array.json"
# Restore the original NumPy alias semantics before compiling/importing ProDy.
"$PY" -m pip install --no-deps --only-binary=:all: --target "$OVERLAY" \
 --report "$OVERLAY/install-array.json" 'numpy==1.23.5' 'scipy==1.12.0' 'biopython==1.79'
export PYTHONPATH="$OVERLAY"
"$PY" -m pip install --no-deps --no-build-isolation --target "$OVERLAY" \
 --report "$OVERLAY/install-parser.json" \
 'ProDy==2.4.1' 'pyparsing==3.1.1' 'ml-collections==0.1.1' \
 'dm-tree==0.1.8' 'absl-py==2.1.0' 'contextlib2==21.6.0' 'setuptools==75.8.0' 'six==1.16.0'
"$PY" -m pip check
"$PY" scripts/audit_ligandmpnn_install.py \
 --source outputs/tools/ligandmpnn-26ec57ac --bundle checkpoints/joint-codesign/ligandmpnn \
 --environment-description 'Read-only esmfold_hf Python3.10/Torch2.5.1 plus original NumPy1.23.5,ProDy2.4.1,Bio1.79,SciPy1.12 parser overlay; compatibility gate only' \
 --output "$OVERLAY/cpu-verification-$SLURM_JOB_ID.json"
"$PY" -m pip freeze > "$OVERLAY/resolved-packages-$SLURM_JOB_ID.txt"
