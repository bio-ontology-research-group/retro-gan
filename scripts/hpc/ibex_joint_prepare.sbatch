#!/bin/bash
#SBATCH --job-name=retro-joint-prep
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/joint-prepare-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/joint/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/joint"
export PIXI_CACHE_DIR="$ROOT/outputs/cache/pixi-joint"
export XDG_CACHE_HOME="$ROOT/outputs/cache/joint"
export HF_HOME="$XDG_CACHE_HOME/huggingface" DATA_PATH="$ROOT/data/joint-codesign/rfd4"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/src"
mkdir -p "$TMPDIR" "$LOCAL_DRIVE_MOUNT" "$XDG_CACHE_HOME" "$HF_HOME" "$DATA_PATH"
for name in rfd3na rfd4; do
  mkdir -p "outputs/envs/$name"
  cp "configs/environments/$name-pixi.toml" "outputs/envs/$name/pixi.toml"
  cp "configs/environments/$name-pixi.lock" "outputs/envs/$name/pixi.lock"
  outputs/tools/pixi install --locked --manifest-path "outputs/envs/$name/pixi.toml"
done
PY="$ROOT/outputs/envs/rfd3na/.pixi/envs/default/bin/python"
"$PY" scripts/rfd3na_environment_smoke.py --source "$ROOT/outputs/tools/foundry-1acc43ad" --output "outputs/envs/rfd3na/environment-$SLURM_JOB_ID.json"
"$PY" scripts/joint_retron.py preflight \
  --prepared configs/joint_codesign/synthetic_40rna_80protein_v2 \
  --source outputs/tools/foundry-1acc43ad \
  --checkpoint checkpoints/joint-codesign/rfd3na/rfd3na-1190.ckpt \
  --checkpoint-receipt checkpoints/joint-codesign/rfd3na/manifest.json \
  --output "outputs/joint-rfd3na-preflight-$SLURM_JOB_ID"
"$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python" scripts/rfd4_environment_smoke.py --output "outputs/envs/rfd4/environment-$SLURM_JOB_ID.json"
