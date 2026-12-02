#!/bin/bash
#SBATCH --job-name=retro-rf3-input
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rf3-input-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source/predictors-a924388"
(cd "$SNAPSHOT" && echo "d0dfacfee7e1bdd11f0d10b4777bb117b90299d4db2842ff3bf2514f501260c8  SHA256SUMS" | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
export TMPDIR="$ROOT/work/rf3/tmp/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rf3"
export LOCAL_DRIVE_MOUNT="$ROOT/work/rf3"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PIP_CACHE_DIR="$TMPDIR/pip-cache"
unset LOCAL_MSA_DIRS
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
PY="$ROOT/outputs/envs/rfd3na/.pixi/envs/default/bin/python"
# Separate assessment-only overlay; never modify the shared Foundry environment.
"$PY" -m pip install --no-deps --target outputs/envs/rf3-structure-deps 'biopython==1.86'
export PYTHONPATH="$SNAPSHOT/src:$ROOT/outputs/envs/rf3-structure-deps"
"$PY" - <<'PY'
import Bio
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
assert Bio.__version__=='1.86'
print('Independent coordinate parser import passed:',Bio.__version__)
PY
"$PY" "$SNAPSHOT/scripts/run_rf3_evaluator.py" --phase prepare \
 --source outputs/tools/foundry-1acc43ad --bundle checkpoints/joint-codesign/rf3 \
 --input data/structure_reference/transfer_panel_v1/Ec83_development/native_binary.yaml \
 --name Ec83_development --output outputs/joint-rf3-input-orix-v1 \
 --settings "$SNAPSHOT/configs/joint_codesign/rf3_evaluation_v1.json"
