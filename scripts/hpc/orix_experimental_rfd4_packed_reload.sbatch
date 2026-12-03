#!/bin/bash
#SBATCH --job-name=retro-exp-packed-reload
#SBATCH --partition=pi-hohndor
#SBATCH --account=pi-hohndor
#SBATCH --qos=pi-hohndor
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --mem=64G
#SBATCH --time=00:04:00
#SBATCH --signal=B:TERM@30
#SBATCH --no-requeue
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/experimental-packed-reload-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
PLAN=${1:?Reviewed packed reload plan required}
SHA=${2:?Exact plan digest required}
printf '%s  %s\n' "$SHA" "$PLAN" | sha256sum --strict --check
RUNNER=$(python3 - "$PLAN" "$0" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

r = json.loads(Path(sys.argv[1]).read_text())['refs']
for key in ('supervisor','launcher','packed_helpers','continuation_helpers'):
    ref = r[key]; p = Path(ref['path'])
    if p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest() != ref['sha256']:
        raise ValueError('Changed packed reload implementation')
if hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest() != r['launcher']['sha256']:
    raise ValueError('Submitted packed launcher differs')
print(Path(r['supervisor']['path']).resolve())
PY
)
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec srun --exact --cpu-bind=threads "$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python" -B -E -s "$RUNNER" \
    --plan "$PLAN" --plan-sha256 "$SHA"
