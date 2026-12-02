#!/bin/bash
#SBATCH --job-name=retro-boltz-offline
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/boltz-offline-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/boltz-offline/tmp/$SLURM_JOB_ID"
export PIXI_CACHE_DIR="$ROOT/outputs/cache/pixi-boltz-offline"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p "$TMPDIR" "$PIXI_CACHE_DIR" outputs/envs/boltz2-offline-v1
# Read-only cache snapshot; never mutate the active install cache/prefix.
cp -a outputs/cache/pixi-boltz/pkgs "$PIXI_CACHE_DIR/"
cp outputs/boltz-fallback-env-spec/pixi.toml outputs/boltz-fallback-env-spec/pixi.lock outputs/envs/boltz2-offline-v1/
env HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9 NO_PROXY= outputs/tools/pixi install --locked --manifest-path outputs/envs/boltz2-offline-v1/pixi.toml
PY="$ROOT/outputs/envs/boltz2-offline-v1/.pixi/envs/default/bin/python"
"$PY" scripts/install_locked_wheel_set.py --locked-artifacts outputs/boltz-locked-pypi-artifacts.json \
 --artifacts outputs/boltz-fallback-wheels-432834 outputs/boltz-fallback-downloads-v1 \
 --receipt "outputs/envs/boltz2-offline-v1/locked-wheel-install-$SLURM_JOB_ID.json" \
 --source-lock configs/environments/boltz2-pixi.lock --conda-lock outputs/envs/boltz2-offline-v1/pixi.lock
"$PY" scripts/boltz_environment_audit.py --output "outputs/envs/boltz2-offline-v1/environment-$SLURM_JOB_ID.json"
"$PY" - "$SLURM_JOB_ID" <<'PYCHECK'
import json,sys
from pathlib import Path
actual=json.loads(Path('outputs/envs/boltz2-offline-v1/environment-'+sys.argv[1]+'.json').read_text())
expected=json.loads(Path('configs/environments/boltz2-source-sha256.json').read_text())
assert actual['source_sha256']==expected['source_sha256'], 'Installed Boltz code differs from the pinned original audit'
print('All four original Boltz source SHA256 values match')
PYCHECK
