#!/bin/bash
#SBATCH --job-name=retro-ligandmpnn-cpu
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/ligandmpnn-cpu-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/ligandmpnn-cpu/tmp/$SLURM_JOB_ID"
export PIP_CACHE_DIR="$TMPDIR/pip-cache"
export PIXI_CACHE_DIR="$ROOT/outputs/cache/pixi-ligandmpnn-cpu-v1"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=""
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PREFIX="$ROOT/outputs/envs/ligandmpnn-cpu-v1"
SNAPSHOT="$ROOT/outputs/source/ligandmpnn-cpu-preparation-v1"
test ! -e "$PREFIX/pixi.toml"
mkdir -p "$TMPDIR" "$PREFIX" "$PIXI_CACHE_DIR/pkgs"
(cd "$SNAPSHOT" && echo "5b2c3bff8f245ec7850c4e40b6c13fe6a51c9d583b6426f7221a7039d2cb755a  SHA256SUMS" | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
# Copy only the cached Python package into a private cache; never alter the source cache.
cp -a /home/hohndor/.cache/rattler/cache/pkgs/python-3.10.20-h3c07f61_0_cpython "$PIXI_CACHE_DIR/pkgs/"
cp "$SNAPSHOT/ligandmpnn-cpu-pixi.toml" "$PREFIX/pixi.toml"
/home/hohndor/.pixi/bin/pixi install --manifest-path "$PREFIX/pixi.toml"
PY="$PREFIX/.pixi/envs/default/bin/python"
# NumPy must be present before the unchanged ProDy source build.
"$PY" -m pip install --no-deps --only-binary=:all: --report "$PREFIX/install-numpy.json" 'numpy==1.23.5'
"$PY" -m pip install --no-deps --no-build-isolation --report "$PREFIX/install-model.json" \
 -r "$SNAPSHOT/ligandmpnn-cpu-requirements.txt"
"$PY" -m pip check
"$PY" "$SNAPSHOT/audit_ligandmpnn_install.py" \
 --source outputs/tools/ligandmpnn-26ec57ac --bundle checkpoints/joint-codesign/ligandmpnn \
 --environment-description 'Isolated Pixi Python3.10.20 with original Torch2.2.1 CPU build, NumPy1.23.5,ProDy2.4.1,Bio1.79,SciPy1.12 and pinned parser support; CUDA-only dependencies omitted' \
 --output "$PREFIX/cpu-verification-$SLURM_JOB_ID.json"
"$PY" -m pip freeze > "$PREFIX/resolved-packages-$SLURM_JOB_ID.txt"
"$PY" - "$PREFIX" "$SLURM_JOB_ID" "$SNAPSHOT" <<'PYVERIFY'
import hashlib,json,sys
from pathlib import Path
prefix=Path(sys.argv[1]);job=sys.argv[2];snapshot=Path(sys.argv[3])
receipt=json.loads((prefix/f'cpu-verification-{job}.json').read_text())
expected={'torch':'2.2.1+cpu','numpy':'1.23.5','ProDy':'2.4.1','biopython':'1.79','scipy':'1.12.0'}
assert all(receipt['packages'][k]==v for k,v in expected.items())
assert receipt['python'].startswith('3.10.20')
files=['pixi.toml','pixi.lock','install-numpy.json','install-model.json',f'cpu-verification-{job}.json',f'resolved-packages-{job}.txt']
report={'status':'isolated_original_torch_CPU_runtime_verified','job_id':job,'snapshot_manifest_sha256':hashlib.sha256((snapshot/'SHA256SUMS').read_bytes()).hexdigest(),'files':{f:hashlib.sha256((prefix/f).read_bytes()).hexdigest() for f in files},'benchmark_executed':False,'sequence_sampling_executed':False}
(prefix/f'ready-{job}.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
PYVERIFY
