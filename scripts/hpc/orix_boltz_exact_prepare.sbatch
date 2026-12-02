#!/bin/bash
#SBATCH --job-name=retro-boltz-offline
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/boltz-offline-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source/predictors-a924388"
(cd "$SNAPSHOT" && echo "d0dfacfee7e1bdd11f0d10b4777bb117b90299d4db2842ff3bf2514f501260c8  SHA256SUMS" | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
export TMPDIR="$ROOT/work/boltz-offline/tmp/$SLURM_JOB_ID"
export PIXI_CACHE_DIR="$ROOT/outputs/cache/pixi-boltz-offline"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PIP_CACHE_DIR="$TMPDIR/pip-cache"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p "$TMPDIR" "$PIXI_CACHE_DIR" outputs/envs/boltz2-offline-v1
# Read-only cache snapshot; never mutate the active install cache/prefix.
cp -a outputs/cache/pixi-rfd3na/pkgs "$PIXI_CACHE_DIR/"
cp outputs/boltz-fallback-env-spec/pixi.toml outputs/boltz-fallback-env-spec/pixi.lock outputs/envs/boltz2-offline-v1/
env HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9 NO_PROXY= /home/hohndor/.pixi/bin/pixi install --locked --manifest-path outputs/envs/boltz2-offline-v1/pixi.toml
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
"$PY" - <<'PYSTAGE'
import json,shutil
from pathlib import Path
cache=Path('checkpoints/boltz2');manifest=json.loads((cache/'manifest.json').read_text())
source=Path('/mnt/data/u/hohndor/boltz/cache')
for entry in manifest['files']:
    relative=Path(entry['path'])
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe cache member')
    target=cache/relative;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise ValueError('Private cache member already exists; preserve and inspect')
    shutil.copy2(source/relative,target)
PYSTAGE
export PYTHONPATH="$SNAPSHOT/src"
"$PY" "$SNAPSHOT/scripts/run_boltz_case.py" --phase cache --cache checkpoints/boltz2
"$PY" - <<'PYVERIFY'
import json,hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path("outputs/source/predictors-a924388").resolve()))
from scripts.run_boltz_case import verify_prepared,sha
root=Path('outputs/joint-boltz-panel-orix-v1');summary=json.loads((root/'prepare_all_summary.json').read_text())
for case in summary['cases']:
    name=case['case_id'];folder=root/'cases'/name;receipt=json.loads((folder/'prepared.json').read_text())
    assert receipt['input_sha256']==sha(root/'inputs'/(name+'.yaml'))
    assert receipt['settings_sha256']==sha(Path('configs/joint_codesign/boltz_prediction_v1.json'))
    assert receipt['source_sha256']['offline_runner']==sha(Path('scripts/run_boltz_case.py'))
    verify_prepared(folder/f'boltz_results_{name}'/'processed',receipt)
Path('outputs/envs/boltz2-offline-v1/orix_ready.json').write_text(json.dumps({'verified_cases':len(summary['cases']),'settings_sha256':sha(Path('configs/joint_codesign/boltz_prediction_v1.json')),'private_cache_manifest_sha256':sha(Path('checkpoints/boltz2/manifest.json')),'scope':'CPU-only exact runtime/cache/prepared-input verification'},indent=2)+'\n')
print('All49 transferred case inventories verified on ORIX')
PYVERIFY
