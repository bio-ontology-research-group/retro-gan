#!/bin/bash
#SBATCH --job-name=retro-rfd4-adapt-pilot
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:a100:1
#SBATCH --nodelist=gpu101-16-l
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rfd4-adapt-%j.log
# gpu101-16-l was verified by full RFD4 pilot56953435 as A100-SXM4-80GB.
# Only the first25-update pilot has a provisional30-minute budget.
# Resume/full-trial walltime requires measurement review; no automatic resubmission.
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
MANIFEST=${1:?Reviewed execution manifest required}
MANIFEST_SHA=${2:?Reviewed execution manifest SHA256 required}
TRIAL=${3:?Trial lr1e-5 or lr3e-5 required}
STAGE=${4:?Stage pilot, complete or resume required}
shift 4
case "$TRIAL" in lr1e-5|lr3e-5) ;; *) exit 2;; esac
case "$STAGE" in pilot|complete|resume) ;; *) exit 2;; esac
SNAPSHOT=$(python3 - "$MANIFEST" "$MANIFEST_SHA" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);assert hashlib.sha256(p.read_bytes()).hexdigest()==sys.argv[2]
c=json.loads(p.read_text());assert c['status']=='reviewed_for_execution'
print(Path(c['source_snapshot']).resolve())
PY
)
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$ROOT/work/rfd4-adaptation/tmp/$SLURM_JOB_ID" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd4-adaptation"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY="$ROOT/outputs/envs/rfd4-cached-v2/.pixi/envs/default/bin/python"
RUN="outputs/joint-rfd4-adaptation-msa-v1/$TRIAL/$STAGE-$SLURM_JOB_ID"
mkdir -p "$TMPDIR" "$(dirname "$RUN")"
mkdir "$RUN"
sha256sum "$MANIFEST" "$SNAPSHOT/SHA256SUMS" scripts/hpc/ibex_rfd4_adaptation_trial.sbatch > "$RUN/launch-source-sha256.txt"
GPU_UUID=$("$PY" - <<'PY'
import torch,uuid
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert 'A100' in p.name and p.total_memory>=80_000_000_000,(p.name,p.total_memory)
print('GPU-'+str(uuid.UUID(str(p.uuid).removeprefix('GPU-'))))
PY
)
nvidia-smi --id="$GPU_UUID" --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$RUN/gpu.csv"
nvidia-smi --id="$GPU_UUID" --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total \
  --format=csv -l 2 > "$RUN/gpu-utilization.csv" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true; wait "$MONITOR_PID" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$RUN/resource-time.txt" "$PY" "$SNAPSHOT/scripts/run_rfd4_adaptation_stage.py" \
  --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA" --phase train \
  --trial "$TRIAL" --stage "$STAGE" --output "$RUN/train" "$@"
