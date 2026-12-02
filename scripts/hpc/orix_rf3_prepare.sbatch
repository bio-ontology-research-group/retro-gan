#!/bin/bash
#SBATCH --job-name=retro-rf3-prep
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rf3-prepare-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/rf3/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/rf3"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rf3"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
# Read-only reuse: same pinned Foundry distribution already includes RF3 code;
# no optional CUDA kernels are installed or required for this CPU import check.
PY="$ROOT/outputs/envs/rfd3na/.pixi/envs/default/bin/python"
"$PY" - <<'PY'
import torch,rf3
from rf3.inference_engines.rf3 import RF3InferenceEngine
print('RF3 CPU import passed; CUDA initialized:',torch.cuda.is_initialized(),flush=True)
PY
"$PY" scripts/stage_rf3_checkpoint.py --source outputs/tools/foundry-1acc43ad --output checkpoints/joint-codesign/rf3
