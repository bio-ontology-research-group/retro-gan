#!/bin/bash
#SBATCH --job-name=retro-rfd3-init-boundary-v2
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rfd3-init-boundary-v2-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source-audit/rfd3-initializer-boundary-v2"
SNAPSHOT_SHA=${1:?Reviewed immutable source manifest SHA256 required}
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
"$PY" - "$SNAPSHOT" "$SNAPSHOT_SHA" <<'PY'
from pathlib import Path
import hashlib,sys
root=Path(sys.argv[1]);manifest=root/'SHA256SUMS'
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==sys.argv[2]
for line in manifest.read_text().splitlines():
    wanted,name=line.split('  ',1);p=root/name
    assert p.is_file() and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==wanted,name
PY
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=17
export RFD3_LOW_MEMORY_MODE=0 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TMPDIR="$ROOT/work/rfd3-zero-mask/$SLURM_JOB_ID" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd3-zero-mask"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd3na" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
RUN="outputs/software-validation/rfd3-initializer-boundary-v2-$SLURM_JOB_ID"
mkdir -p "$TMPDIR" "$(dirname "$RUN")"
mkdir "$RUN"
sha256sum "$SNAPSHOT/SHA256SUMS" "$SNAPSHOT/scripts/hpc/ibex_rfd3_initializer_boundary.sbatch" > "$RUN/launch-sha256.txt"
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
/usr/bin/time -v -o "$RUN/resource-time.txt" "$PY" "$SNAPSHOT/scripts/smoke_rfd3_initializer_boundary.py" \
  --source outputs/tools/foundry-1acc43ad \
  --checkpoint checkpoints/joint-codesign/rfd3na/rfd3na-1190.ckpt \
  --checkpoint-receipt checkpoints/joint-codesign/rfd3na/manifest.json \
  --prepared "$SNAPSHOT/configs/joint_codesign/synthetic_40rna_80protein_v2" \
  --protocol "$SNAPSHOT/configs/joint_codesign/rfd3_initializer_boundary_v2.json" \
  --output "$RUN/validation" --threads 8
