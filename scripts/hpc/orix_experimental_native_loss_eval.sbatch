#!/bin/bash
#SBATCH --job-name=retro-exp-native-loss
#SBATCH --partition=pi-hohndor
#SBATCH --account=pi-hohndor
#SBATCH --qos=pi-hohndor
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/experimental-native-loss-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
PLAN=${1:?Reviewed runtime plan required}
PLAN_SHA=${2:?Exact reviewed runtime plan SHA256 required}
printf '%s  %s\n' "$PLAN_SHA" "$PLAN" | sha256sum --strict --check
RUNNER=$(python3 - "$PLAN" "$0" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

plan = json.loads(Path(sys.argv[1]).read_text())
for key in ('runtime_launcher', 'batch_script'):
    ref = plan[key]
    path = Path(ref['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != ref['sha256'] or path.is_symlink():
        raise ValueError('Evaluation orchestration source changed')
if hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest() != plan['batch_script']['sha256']:
    raise ValueError('Submitted evaluation script differs')
print(Path(plan['runtime_launcher']['path']).resolve())
PY
)
parent="$ROOT/work/experimental-fragments/native-loss"
mkdir -p "$parent"
exec "$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python" -B -I "$RUNNER" \
    --phase evaluate --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --work "$parent/$SLURM_JOB_ID"
