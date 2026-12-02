#!/bin/bash
#SBATCH --job-name=retro-joint-cached
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/joint-cached-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/joint-cached/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/joint-cached"
export PIXI_CACHE_DIR="$ROOT/outputs/cache/pixi-joint-offline-432747"
export XDG_CACHE_HOME="$ROOT/outputs/cache/joint-cached"
export HF_HOME="$XDG_CACHE_HOME/huggingface" DATA_PATH="$ROOT/data/joint-codesign/rfd4"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/src"
mkdir -p "$TMPDIR" "$LOCAL_DRIVE_MOUNT" "$XDG_CACHE_HOME" "$HF_HOME" "$DATA_PATH"
# Reuse the verified transferred runtime cache. Editable source builds may
# fetch their small Hatchling metadata/dependencies; runtime locks stay fixed.
for name in rfd3na rfd4; do
  mkdir "outputs/envs/$name-cached-v2"
  cp "configs/environments/$name-pixi.toml" "outputs/envs/$name-cached-v2/pixi.toml"
  cp "configs/environments/$name-pixi.lock" "outputs/envs/$name-cached-v2/pixi.lock"
  timeout 300 outputs/tools/pixi install --locked --manifest-path "outputs/envs/$name-cached-v2/pixi.toml"
done
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
"$PY" scripts/rfd3na_environment_smoke.py --source "$ROOT/outputs/tools/foundry-1acc43ad" --output "outputs/envs/rfd3na-cached-v2/environment-$SLURM_JOB_ID.json"
"$PY" scripts/joint_retron.py preflight \
  --prepared configs/joint_codesign/synthetic_40rna_80protein_v2 \
  --source outputs/tools/foundry-1acc43ad \
  --checkpoint checkpoints/joint-codesign/rfd3na/rfd3na-1190.ckpt \
  --checkpoint-receipt checkpoints/joint-codesign/rfd3na/manifest.json \
  --output "outputs/joint-rfd3na-cached-preflight-$SLURM_JOB_ID"
"$ROOT/outputs/envs/rfd4-cached-v2/.pixi/envs/default/bin/python" scripts/rfd4_environment_smoke.py --output "outputs/envs/rfd4-cached-v2/environment-$SLURM_JOB_ID.json"
