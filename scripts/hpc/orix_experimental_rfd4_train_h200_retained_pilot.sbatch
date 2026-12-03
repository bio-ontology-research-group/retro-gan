#!/bin/bash
# First25 actual updates only; no continuation or longer allocation is authorized here.
#SBATCH --job-name=retro-exp-train25-retain
#SBATCH --partition=pi-hohndor
#SBATCH --account=pi-hohndor
#SBATCH --qos=pi-hohndor
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/experimental-train25-retain-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
PLAN=${1:?Exact reviewed pilot plan required}
PLAN_SHA=${2:?Pilot plan SHA256 required}
export EXPERIMENTAL_PILOT_PLAN="$PLAN" EXPERIMENTAL_PILOT_PLAN_SHA="$PLAN_SHA"
SNAPSHOT=$(python3 - <<'PY'
import hashlib,json,os
from pathlib import Path
p=Path(os.environ['EXPERIMENTAL_PILOT_PLAN'])
assert hashlib.sha256(p.read_bytes()).hexdigest()==os.environ['EXPERIMENTAL_PILOT_PLAN_SHA']
c=json.loads(p.read_text());assert c['status']=='parent_approved_experimental_fragment_training' and c['gpu_pilot_authorized'] is True
r=c['refs']['source_manifest'];p=Path(r['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
print(p.resolve().parent)
PY
)
RUNNER=$(python3 - <<'PY'
import hashlib,json,os
from pathlib import Path
c=json.loads(Path(os.environ['EXPERIMENTAL_PILOT_PLAN']).read_text())
for name in ['dispatcher','launcher','retry_dispatcher','driver_preflight','prior_failure_parent_review','runtime_entrypoint']:
 r=c['refs'][name];p=Path(r['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
print(Path(c['refs']['retry_dispatcher']['path']).resolve())
PY
)
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export TMPDIR="$ROOT/work/experimental-fragments/train/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
export LOCAL_DRIVE_MOUNT="$ROOT/work/experimental-fragments" XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4"
PY="$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python"
RUN=outputs/experimental-rfd4-fragments-v1-train-retained-v3
test ! -e "$RUN"
"$PY" "$RUNNER" --phase validate --plan "$PLAN" --plan-sha256 "$PLAN_SHA"
mkdir "$RUN"
sha256sum "$PLAN" "$SNAPSHOT/SHA256SUMS" "$RUNNER" > "$RUN/launch-sha256.txt"
DRIVER_HELPER=$(python3 - <<'PY'
import json,os
from pathlib import Path
print(Path(json.loads(Path(os.environ['EXPERIMENTAL_PILOT_PLAN']).read_text())['refs']['driver_preflight']['path']).resolve())
PY
)
export TRITON_LIBCUDA_PATH="$TMPDIR/cuda-driver"
GPU_UUID=$("$PY" - <<'PY'
import torch,uuid
assert torch.cuda.device_count()==1
print('GPU-'+str(uuid.UUID(str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-'))))
PY
)
test "$(nvidia-smi --id="$GPU_UUID" --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')" = "$GPU_UUID"
nvidia-smi --id="$GPU_UUID" --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$RUN/gpu.csv"
nvidia-smi --id="$GPU_UUID" --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total --format=csv -l 2 > "$RUN/gpu-utilization.csv" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true; wait "$MONITOR_PID" 2>/dev/null || true' EXIT
VERIFIED_GPU_UUID=$(/usr/bin/time -v -o "$RUN/driver-preflight-time.txt" "$PY" "$DRIVER_HELPER" --directory "$TRITON_LIBCUDA_PATH" --output "$RUN/device.json")
test "$VERIFIED_GPU_UUID" = "$GPU_UUID"
set +e
/usr/bin/time -v -o "$RUN/resource-time.txt" "$PY" "$RUNNER" --phase train --plan "$PLAN" --plan-sha256 "$PLAN_SHA"
RESULT=$?
set -e
printf '%s\n' "$RESULT" > "$RUN/native_exit_code.txt"
exit "$RESULT"
