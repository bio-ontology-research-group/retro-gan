#!/bin/bash
#SBATCH --job-name=retro-joint-offline
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/joint-offline-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/joint-offline/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/joint-offline"
export PIXI_CACHE_DIR="$ROOT/outputs/cache/pixi-joint-offline-432747"
export XDG_CACHE_HOME="$ROOT/outputs/cache/joint-offline"
export HF_HOME="$XDG_CACHE_HOME/huggingface" DATA_PATH="$ROOT/data/joint-codesign/rfd4"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/src"
mkdir -p "$TMPDIR" "$LOCAL_DRIVE_MOUNT" "$XDG_CACHE_HOME" "$HF_HOME" "$DATA_PATH"
# Pixi0.67 has no native --offline flag. Block outbound package requests
# with standard closed-loopback proxies; missing cached inputs fail promptly.
export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9
export http_proxy=$HTTP_PROXY https_proxy=$HTTPS_PROXY all_proxy=$ALL_PROXY NO_PROXY='' no_proxy=''
export UV_OFFLINE=true PIXI_OFFLINE=true
for name in rfd3na rfd4; do
  mkdir "outputs/envs/$name-offline-v1"
  cp "configs/environments/$name-pixi.toml" "outputs/envs/$name-offline-v1/pixi.toml"
  cp "configs/environments/$name-pixi.lock" "outputs/envs/$name-offline-v1/pixi.lock"
  timeout 300 outputs/tools/pixi install --locked --manifest-path "outputs/envs/$name-offline-v1/pixi.toml"
done
PY="$ROOT/outputs/envs/rfd3na-offline-v1/.pixi/envs/default/bin/python"
"$PY" scripts/rfd3na_environment_smoke.py --source "$ROOT/outputs/tools/foundry-1acc43ad" --output "outputs/envs/rfd3na-offline-v1/environment-$SLURM_JOB_ID.json"
"$PY" scripts/joint_retron.py preflight \
  --prepared configs/joint_codesign/synthetic_40rna_80protein_v2 \
  --source outputs/tools/foundry-1acc43ad \
  --checkpoint checkpoints/joint-codesign/rfd3na/rfd3na-1190.ckpt \
  --checkpoint-receipt checkpoints/joint-codesign/rfd3na/manifest.json \
  --output "outputs/joint-rfd3na-offline-preflight-$SLURM_JOB_ID"
"$ROOT/outputs/envs/rfd4-offline-v1/.pixi/envs/default/bin/python" scripts/rfd4_environment_smoke.py --output "outputs/envs/rfd4-offline-v1/environment-$SLURM_JOB_ID.json"
