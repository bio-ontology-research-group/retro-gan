#!/bin/bash
#SBATCH --job-name=retro-boltz-cache
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/boltz-cache-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/boltz-cache/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
python3 scripts/recover_locked_wheel_cache.py --locked-artifacts outputs/boltz-locked-pypi-artifacts.json \
 --cache /home/hohndor/.cache/pip --output "outputs/boltz-fallback-wheels-$SLURM_JOB_ID"
