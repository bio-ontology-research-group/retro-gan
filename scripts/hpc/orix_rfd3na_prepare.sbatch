#!/bin/bash
#SBATCH --job-name=retro-rfd3na-prep
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rfd3na-prepare-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/rfd3na/tmp"
export LOCAL_DRIVE_MOUNT="$ROOT/work/rfd3na"
export PIXI_CACHE_DIR="$ROOT/outputs/cache/pixi-rfd3na"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd3na"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p "$TMPDIR" "$LOCAL_DRIVE_MOUNT" "$PIXI_CACHE_DIR" "$XDG_CACHE_HOME" outputs/envs/rfd3na checkpoints/joint-codesign/rfd3na
SOURCE="$ROOT/outputs/tools/foundry-1acc43ad"
test "$(git -C "$SOURCE" rev-parse HEAD)" = 1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb
test -z "$(git -C "$SOURCE" status --porcelain)"
cp configs/environments/rfd3na-pixi.toml outputs/envs/rfd3na/pixi.toml
/home/hohndor/.pixi/bin/pixi install --manifest-path outputs/envs/rfd3na/pixi.toml
PY="$ROOT/outputs/envs/rfd3na/.pixi/envs/default/bin/python"
"$PY" scripts/rfd3na_environment_smoke.py --source "$SOURCE" --output "outputs/envs/rfd3na/environment-$SLURM_JOB_ID.json"
"$PY" scripts/stage_rfd3na_checkpoint.py --source "$SOURCE" --output checkpoints/joint-codesign/rfd3na
