#!/bin/bash
#SBATCH --job-name=retro-rfd4-adapt-cpu
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rfd4-adapt-cpu-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
MANIFEST=${1:?Reviewed execution manifest required}
MANIFEST_SHA=${2:?Reviewed execution manifest SHA256 required}
PHASE=${3:?CPU phase prepare or select required}
shift 3
case "$PHASE" in prepare|select) ;; *) exit 2;; esac
SNAPSHOT=$(python3 - "$MANIFEST" "$MANIFEST_SHA" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);assert hashlib.sha256(p.read_bytes()).hexdigest()==sys.argv[2]
c=json.loads(p.read_text());assert c['status']=='reviewed_for_execution'
print(Path(c['source_snapshot']).resolve())
PY
)
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export TMPDIR="$ROOT/work/rfd4-adaptation/tmp/$SLURM_JOB_ID" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd4-adaptation"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p "$TMPDIR"
PY="$ROOT/outputs/envs/rfd4-cached-v2/.pixi/envs/default/bin/python"
/usr/bin/time -v "$PY" "$SNAPSHOT/scripts/run_rfd4_adaptation_stage.py" \
  --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA" --phase "$PHASE" "$@"
