#!/bin/bash
#SBATCH --job-name=retro-rf3-input
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rf3-input-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/rf3/tmp/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rf3"
export LOCAL_DRIVE_MOUNT="$ROOT/work/rf3"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset LOCAL_MSA_DIRS
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
# Separate assessment-only overlay; never modify the shared Foundry environment.
"$PY" -m pip install --no-deps --target outputs/envs/rf3-structure-deps 'biopython==1.86'
export PYTHONPATH="$ROOT/src:$ROOT/outputs/envs/rf3-structure-deps"
"$PY" - <<'PY'
import Bio
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
assert Bio.__version__=='1.86'
print('Independent coordinate parser import passed:',Bio.__version__)
PY
"$PY" scripts/run_rf3_evaluator.py --phase prepare \
 --source outputs/tools/foundry-1acc43ad --bundle checkpoints/joint-codesign/rf3 \
 --input data/structure_reference/transfer_panel_v1/Ec83_development/native_binary.yaml \
 --name Ec83_development --output outputs/joint-rf3-input-ibex-cached-v1
