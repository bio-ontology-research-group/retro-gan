#!/bin/bash
#SBATCH --job-name=retro-rfd3-motif-capacity
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:a100:1
#SBATCH --nodelist=gpu101-16-l
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rfd3-motif-capacity-%j.log
# Preparation only until exact GPU equivalence and this experiment are reviewed.
# gpu101-16-l was measured as A10080GB; generic a100 does not guarantee80GB.
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source-audit/rfd3-motif-zero-capacity-v1"
SNAPSHOT_SHA=${1:?Reviewed immutable source manifest SHA256 required}
PROOF_SHA=${2:?Reviewed successful GPU equivalence receipt SHA256 required}
PROOF=outputs/software-validation/rfd3-zero-mask-gpu-56961354/validation/comparison.json
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
"$PY" - "$SNAPSHOT" "$SNAPSHOT_SHA" "$PROOF" "$PROOF_SHA" <<'PY'
from pathlib import Path
import hashlib,json,re,sys
root=Path(sys.argv[1]);manifest=root/'SHA256SUMS'
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==sys.argv[2]
for line in manifest.read_text().splitlines():
    wanted,name=line.split('  ',1);p=root/name
    assert p.is_file() and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==wanted,name
assert re.fullmatch('[0-9a-f]{64}',sys.argv[4])
p=Path(sys.argv[3]);assert hashlib.sha256(p.read_bytes()).hexdigest()==sys.argv[4]
assert json.loads(p.read_text())['status']=='passed'
PY
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=17
export RFD3_LOW_MEMORY_MODE=0 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TMPDIR="$ROOT/work/rfd3-motif-capacity/$SLURM_JOB_ID" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd3-motif-capacity"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd3na" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
RUN="outputs/joint-rfd3-motif-zero-capacity-v1"
mkdir -p "$TMPDIR"
mkdir "$RUN"
sha256sum "$SNAPSHOT/SHA256SUMS" "$SNAPSHOT/scripts/hpc/ibex_rfd3_motif_zero_capacity.sbatch" "$PROOF" > "$RUN/launch-sha256.txt"
GPU_UUID=$("$PY" - <<'PY'
import torch,uuid
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert 'A100' in p.name and p.total_memory>=80_000_000_000,(p.name,p.total_memory)
assert torch.cuda.is_bf16_supported()
print('GPU-'+str(uuid.UUID(str(p.uuid).removeprefix('GPU-'))))
PY
)
test "$(nvidia-smi --id="$GPU_UUID" --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')" = "$GPU_UUID"
nvidia-smi --id="$GPU_UUID" --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$RUN/gpu.csv"
nvidia-smi --id="$GPU_UUID" --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total --format=csv -l 2 > "$RUN/gpu-utilization.csv" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true; wait "$MONITOR_PID" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$RUN/resource-time.txt" "$PY" "$SNAPSHOT/scripts/run_rfd3_motif_zero_capacity.py" \
  --source outputs/tools/foundry-1acc43ad \
  --checkpoint checkpoints/joint-codesign/rfd3na/rfd3na-1190.ckpt \
  --checkpoint-receipt checkpoints/joint-codesign/rfd3na/manifest.json \
  --prepared outputs/matched-joint-inputs-v1/rfd3na-joint-467-225/prepared \
  --preflight-receipt outputs/matched-joint-inputs-v1/rfd3na-joint-467-225/preflight/receipt.json \
  --planned outputs/matched-joint-dispatch-final-v1/planned_attempts.json \
  --equivalence "$PROOF" --equivalence-sha256 "$PROOF_SHA" \
  --output "$RUN/design" --threads 8
