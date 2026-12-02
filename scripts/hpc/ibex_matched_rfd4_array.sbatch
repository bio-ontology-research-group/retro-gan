#!/bin/bash
#SBATCH --job-name=retro-rfd4-matched
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --array=0-11%1
#SBATCH --no-requeue
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rfd4-matched-%A_%a.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
MAPPING=${1:?Reviewed target-host chunk mapping required}
MAPPING_SHA=${2:?Reviewed mapping SHA256 required}
SNAPSHOT=$(python3 - "$MAPPING" "$MAPPING_SHA" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);assert hashlib.sha256(p.read_bytes()).hexdigest()==sys.argv[2]
m=json.loads(p.read_text());r=m['runtime_policy'];p=Path(r['path'])
assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
print(Path(json.loads(p.read_text())['backends']['rfd4']['source_snapshot']).resolve())
PY
)
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$ROOT/work/matched-rfd4/$SLURM_ARRAY_JOB_ID/$SLURM_ARRAY_TASK_ID"
export LOCAL_DRIVE_MOUNT="$TMPDIR" XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY="$ROOT/outputs/envs/rfd4-cached-v2/.pixi/envs/default/bin/python"
RUN="outputs/matched-rfd4-array-resources/$SLURM_ARRAY_JOB_ID/$SLURM_ARRAY_TASK_ID"
mkdir -p "$TMPDIR" "$(dirname "$RUN")"
mkdir "$RUN"
sha256sum "$MAPPING" "$SNAPSHOT/SHA256SUMS" "$SNAPSHOT/scripts/hpc/ibex_matched_rfd4_array.sbatch" > "$RUN/launch-sha256.txt"
GPU_UUID=$("$PY" - <<'PY'
import torch,uuid
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert 'A100' in p.name and p.total_memory>=35_000_000_000,(p.name,p.total_memory)
assert torch.cuda.is_bf16_supported()
print('GPU-'+str(uuid.UUID(str(p.uuid).removeprefix('GPU-'))))
PY
)
test "$(nvidia-smi --id="$GPU_UUID" --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')" = "$GPU_UUID"
nvidia-smi --id="$GPU_UUID" --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$RUN/gpu.csv"
nvidia-smi --id="$GPU_UUID" --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total --format=csv -l 2 > "$RUN/gpu-utilization.csv" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true; wait "$MONITOR_PID" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$RUN/resource-time.txt" "$PY" "$SNAPSHOT/scripts/hpc/run_matched_rfd4_chunk.py" run \
  --mapping "$MAPPING" --mapping-sha256 "$MAPPING_SHA" --chunk-index "$SLURM_ARRAY_TASK_ID"
