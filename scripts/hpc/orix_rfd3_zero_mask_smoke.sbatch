#!/bin/bash
#SBATCH --job-name=retro-rfd3-zero-mask-cpu
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rfd3-zero-mask-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source-audit/rfd3-zero-mask-cpu-v1"
SNAPSHOT_SHA=${1:?Reviewed source manifest SHA256 required}
PY="$ROOT/outputs/envs/rfd3na/.pixi/envs/default/bin/python"
"$PY" - "$SNAPSHOT" "$SNAPSHOT_SHA" <<'PY'
from pathlib import Path
import hashlib,sys
root=Path(sys.argv[1]);manifest=root/'SHA256SUMS'
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==sys.argv[2]
for line in manifest.read_text().splitlines():
    wanted,name=line.split('  ',1);p=root/name
    assert p.is_file() and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==wanted,name
PY
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" RFD3_LOW_MEMORY_MODE=0
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TMPDIR="$ROOT/work/rfd3-zero-mask/$SLURM_JOB_ID" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd3-zero-mask"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd3na" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
RUN="outputs/software-validation/rfd3-zero-mask-$SLURM_JOB_ID"
mkdir -p "$TMPDIR" "$(dirname "$RUN")"
mkdir "$RUN"
sha256sum "$SNAPSHOT/SHA256SUMS" "$SNAPSHOT/scripts/hpc/orix_rfd3_zero_mask_smoke.sbatch" > "$RUN/launch-sha256.txt"
/usr/bin/time -v -o "$RUN/resource-time.txt" "$PY" "$SNAPSHOT/scripts/smoke_rfd3_zero_mask.py" \
  --source outputs/tools/foundry-1acc43ad \
  --checkpoint checkpoints/joint-codesign/rfd3na/rfd3na-1190.ckpt \
  --checkpoint-receipt checkpoints/joint-codesign/rfd3na/manifest.json \
  --prepared "$SNAPSHOT/configs/joint_codesign/synthetic_40rna_80protein_v2" \
  --output "$RUN/validation" --threads 8
