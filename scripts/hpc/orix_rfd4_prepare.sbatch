#!/bin/bash
#SBATCH --job-name=retro-rfd4-prep
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rfd4-prepare-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/rfd4/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd4"
export PIXI_CACHE_DIR="$ROOT/outputs/cache/pixi-rfd3na"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4"
export HF_HOME="$ROOT/outputs/cache/rfd4/huggingface" DATA_PATH="$ROOT/data/joint-codesign/rfd4"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p "$TMPDIR" "$LOCAL_DRIVE_MOUNT" "$XDG_CACHE_HOME" "$HF_HOME" "$DATA_PATH" outputs/envs/rfd4
SOURCE="$ROOT/outputs/tools/rfd4-db115afc"
test "$(git -C "$SOURCE" rev-parse HEAD)" = db115afc6ebd9e00157e22151dda3dea94b8f183
test -z "$(git -C "$SOURCE" status --porcelain)"
cp configs/environments/rfd4-pixi.toml outputs/envs/rfd4/pixi.toml
/home/hohndor/.pixi/bin/pixi install --manifest-path outputs/envs/rfd4/pixi.toml
PY="$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python"
"$PY" - <<'PY'
import importlib.metadata,json,torch,rfproteina,rfd4_proteina
from pathlib import Path
import os
receipt={'versions':{x:importlib.metadata.version(x) for x in ['torch','atomworks','rfd4-proteina','peft','biotite']},'cuda_initialized':torch.cuda.is_initialized(),'source_file':str(rfproteina.__file__)}
assert Path(rfproteina.__file__).resolve().is_relative_to(Path('outputs/tools/rfd4-db115afc').resolve())
Path(f'outputs/envs/rfd4/environment-{os.environ["SLURM_JOB_ID"]}.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True)
PY
"$PY" scripts/stage_rfd4_checkpoint.py --output checkpoints/joint-codesign/rfd4
