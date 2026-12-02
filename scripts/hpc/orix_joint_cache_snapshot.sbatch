#!/bin/bash
#SBATCH --job-name=retro-joint-cache
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/joint-cache-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/cache-snapshot/$SLURM_JOB_ID"
mkdir -p "$TMPDIR" "outputs/cache-transfer/$SLURM_JOB_ID"
OUT="$ROOT/outputs/cache-transfer/$SLURM_JOB_ID"
# Snapshot completed package caches only. Active IBEX caches remain untouched.
tar --exclude='uv-cache/.tmp*' --exclude='uv-cache/builds-v0' --exclude='uv-cache/sdists-v9' \
  -I 'zstd -T2 -3' -cf "$OUT/pixi-packages.tar.zst" \
  -C "$ROOT/outputs/cache/pixi-rfd3na" pkgs uv-cache
sha256sum "$OUT/pixi-packages.tar.zst" > "$OUT/sha256.txt"
stat -c '%n %s bytes' "$OUT/pixi-packages.tar.zst"
