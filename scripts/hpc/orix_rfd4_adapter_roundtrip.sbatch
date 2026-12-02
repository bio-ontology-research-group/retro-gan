#!/bin/bash
#SBATCH --job-name=retro-adapter-check
#SBATCH --partition=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/adapter-roundtrip-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source-audit/rfd4-adapter-roundtrip-32c47719"
export PYTHONPATH="$SNAPSHOT" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$ROOT/work/rfd4/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd4"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4" CUDA_VISIBLE_DEVICES=''
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY="$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python"
RUN="outputs/software-validation/rfd4-adapter-roundtrip-$SLURM_JOB_ID"
mkdir -p outputs/software-validation
"$PY" - <<'PY'
import hashlib,json,os
from pathlib import Path
root=Path(os.environ['PYTHONPATH'])
for f,h in json.loads((root/'source-sha256.json').read_text()).items():
 assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
PY
/usr/bin/time -v "$PY" "$SNAPSHOT/smoke_joint_rfd4_adapter_roundtrip.py" \
  --source outputs/tools/rfd4-db115afc --bundle checkpoints/joint-codesign/rfd4 \
  --prepared outputs/joint-rfd4-preflight-432730 --output "$RUN" --threads 8
