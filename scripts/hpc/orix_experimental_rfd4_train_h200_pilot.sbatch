#!/bin/bash
# First25 actual updates only; no continuation or longer allocation is authorized here.
#SBATCH --job-name=retro-exp-train25-h200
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
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/experimental-train25-%j.log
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
for name in ['dispatcher','launcher']:
 r=c['refs'][name];p=Path(r['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
print(Path(c['refs']['dispatcher']['path']).resolve())
PY
)
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export TMPDIR="$ROOT/work/experimental-fragments/train/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
export LOCAL_DRIVE_MOUNT="$ROOT/work/experimental-fragments" XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4"
PY="$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python"
RUN=outputs/experimental-rfd4-fragments-v1-train-pilot
test ! -e "$RUN"
"$PY" "$RUNNER" --phase validate --plan "$PLAN" --plan-sha256 "$PLAN_SHA"
mkdir "$RUN"
sha256sum "$PLAN" "$SNAPSHOT/SHA256SUMS" "$RUNNER" > "$RUN/launch-sha256.txt"
GPU_UUID=$("$PY" - <<'PY'
import json,os,torch,uuid
from pathlib import Path
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert 'H200' in p.name and p.total_memory>=140_000_000_000,(p.name,p.total_memory)
assert torch.cuda.is_bf16_supported()
identifier='GPU-'+str(uuid.UUID(str(p.uuid).removeprefix('GPU-')))
Path('outputs/experimental-rfd4-fragments-v1-train-pilot/device.json').write_text(json.dumps({
 'GPU_name':p.name,'GPU_total_bytes':p.total_memory,'GPU_UUID':identifier,
 'slurm_job_id':os.environ['SLURM_JOB_ID'],'max_updates':25,
 'scope':'Short actual workload pilot; longerORIX job requires separately reviewed utilization>=75% on every requestedGPU.'},indent=2)+'\n')
print(identifier)
PY
)
test "$(nvidia-smi --id="$GPU_UUID" --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')" = "$GPU_UUID"
nvidia-smi --id="$GPU_UUID" --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$RUN/gpu.csv"
nvidia-smi --id="$GPU_UUID" --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total --format=csv -l 2 > "$RUN/gpu-utilization.csv" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true; wait "$MONITOR_PID" 2>/dev/null || true' EXIT
set +e
/usr/bin/time -v -o "$RUN/resource-time.txt" "$PY" "$RUNNER" --phase train --plan "$PLAN" --plan-sha256 "$PLAN_SHA"
RESULT=$?
set -e
printf '%s\n' "$RESULT" > "$RUN/native_exit_code.txt"
exit "$RESULT"
