#!/bin/bash
#SBATCH --job-name=retro-exp-packed
#SBATCH --partition=pi-hohndor
#SBATCH --account=pi-hohndor
#SBATCH --qos=pi-hohndor
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --signal=B:TERM@30
#SBATCH --no-requeue
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/experimental-packed-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
PLAN=${1:?Reviewed packed plan required}
PLAN_SHA=${2:?Exact packed plan SHA256 required}
printf '%s  %s\n' "$PLAN_SHA" "$PLAN" | sha256sum --strict --check
SUPERVISOR=$(python3 - "$PLAN" "$0" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

plan=json.loads(Path(sys.argv[1]).read_text())
for key in ('launcher','packed_supervisor','dispatcher'):
    ref=plan['refs'][key]
    path=Path(ref['path'])
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != ref['sha256']:
        raise ValueError('Changed packed launcher source: '+key)
if hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest() != plan['refs']['launcher']['sha256']:
    raise ValueError('Submitted batch script differs from reviewed launcher')
print(Path(plan['refs']['packed_supervisor']['path']).resolve())
PY
)
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
PY="$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python"
exec srun --exact --cpu-bind=threads "$PY" -B -I -c '
import runpy
import sys
from pathlib import Path
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0], run_name="__main__")
' "$SUPERVISOR" --plan "$PLAN" --plan-sha256 "$PLAN_SHA"
