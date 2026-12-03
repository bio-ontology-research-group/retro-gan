#!/bin/bash
#SBATCH --job-name=retro-exp-final-reload
#SBATCH --partition=pi-hohndor
#SBATCH --account=pi-hohndor
#SBATCH --qos=pi-hohndor
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:04:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/experimental-rfd4-finalize-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
PLAN=${1:?Approved CPU-export plan required}
PLAN_SHA=${2:?Plan SHA256 required}
EXPORT_SHA=${3:?Verified CPU-export SHA256 required}
APPROVAL=${4:?Separate native reload approval required}
APPROVAL_SHA=${5:?Reload approval SHA256 required}
EXPORT=outputs/experimental-rfd4-fragments-v1-finalization-cpu-v4/export.json
printf '%s  %s\n' "$PLAN_SHA" "$PLAN" "$EXPORT_SHA" "$EXPORT" "$APPROVAL_SHA" "$APPROVAL" | sha256sum --strict --check
test ! -e outputs/experimental-rfd4-fragments-v1-finalized-v4
mapfile -t paths < <(python3 - "$PLAN" "$0" "$APPROVAL" "$PLAN_SHA" "$EXPORT_SHA" <<'PY'
from pathlib import Path
import hashlib
import json
import sys

path, launcher, approval, plan_sha, export_sha = sys.argv[1:]
plan = json.loads(Path(path).read_text())
expected = {'status': 'parent_approved_checkpoint200_native_reload_only', 'plan_sha256': plan_sha,
            'cpu_export_sha256': export_sha, 'checkpoint_receipt_sha256': plan['refs']['checkpoint_receipt']['sha256'],
            'optimizer_updates_allowed': 0, 'generation_calls_allowed': 0}
if (plan['status'] != 'parent_approved_checkpoint200_cpu_export'
        or json.loads(Path(approval).read_text()) != expected):
    raise ValueError('Finalization authorizations do not bind the approved state')
for key in ('launcher', 'finalizer', 'driver_preflight', 'source_manifest'):
    ref = plan['refs'][key]
    target = Path(ref['path'])
    if target.is_symlink() or hashlib.sha256(target.read_bytes()).hexdigest() != ref['sha256']:
        raise ValueError('Changed recovery source: '+key)
if hashlib.sha256(Path(launcher).read_bytes()).hexdigest() != plan['refs']['launcher']['sha256']:
    raise ValueError('Submitted finalization launcher differs')
for key in ('finalizer', 'driver_preflight', 'source_manifest'):
    print(Path(plan['refs'][key]['path']).resolve())
PY
)
test "${#paths[@]}" -eq 3
work="$ROOT/work/experimental-fragments/finalization/$SLURM_JOB_ID"
mkdir -p "$work"
export TMPDIR="$work" XDG_CACHE_HOME="$work/cache"
export TRITON_LIBCUDA_PATH="$work/cuda-driver" PYTHONPATH="${paths[2]%/SHA256SUMS}/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
PY="$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python"
uuid=$("$PY" -B "${paths[1]}" --directory "$TRITON_LIBCUDA_PATH" --output "$work/device.json" --max-updates 200)
nvidia-smi --id="$uuid" --query-gpu=timestamp,uuid,utilization.gpu,memory.used --format=csv -l 2 > "$work/gpu-utilization.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
"$PY" -B "${paths[0]}" --phase reload --plan "$PLAN" --plan-sha256 "$PLAN_SHA" \
  --cpu-export-sha256 "$EXPORT_SHA" --reload-approval "$APPROVAL" --reload-approval-sha256 "$APPROVAL_SHA"
