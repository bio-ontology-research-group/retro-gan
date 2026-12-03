#!/bin/bash
# Five previously exposed experimental fragments; native CPU/AE gates only.
#SBATCH --job-name=retro-exp-native-gate
#SBATCH --partition=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --qos=cpu-only
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/experimental-native-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source-audit/experimental-rfd4-native-v1"
PY="$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python"
RUN=outputs/experimental-rfd4-fragments-v1-prepared
RESOURCES="outputs/experimental-rfd4-native-resources/$SLURM_JOB_ID"
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export TMPDIR="$ROOT/work/experimental-fragments/tmp"
export LOCAL_DRIVE_MOUNT="$ROOT/work/experimental-fragments"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4"
export EXPERIMENTAL_SNAPSHOT="$SNAPSHOT" EXPERIMENTAL_RESOURCES="$RESOURCES"
test ! -e "$RUN"
mkdir -p "$RESOURCES" "$TMPDIR"
"$PY" - <<'PY'
import hashlib, importlib, importlib.metadata, json, os, platform
from pathlib import Path
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
inventory=Path('configs/hpc/experimental_fragments_orix_cpu_v1.inputs.json')
assert sha(inventory)=='c489e00aa0b9cc2c38f00e740d52e8e4c653e8d62364afa7f328309f64cc23da'
data=json.loads(inventory.read_text()); snapshot=Path(os.environ['EXPERIMENTAL_SNAPSHOT']).resolve()
assert sha(snapshot/'SHA256SUMS')=='241152e2a0bd14e28014e0df2892ab31bee2b415c2a1366040beec5e9b78a9de'
for record in data['files']:
    path=Path(record['path'])
    assert path.is_file() and not path.is_symlink() and sha(path)==record['sha256'],path
for name in ['experimental_rfd4_training','joint_rfd4_training','joint_diffusion','joint_rfd4','joint_rfd4_invariance']:
    module=importlib.import_module('retro_gan.models.'+name)
    assert Path(module.__file__).resolve()==snapshot/'src/retro_gan/models'/f'{name}.py'
assert sha(Path('outputs/envs/rfd4/pixi.lock'))=='6684a622a587af48cb6a96824cd071afd493168865dd4236f510a2b82b3d3c89'
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import torch
assert not torch.cuda.is_available() and not torch.cuda.is_initialized()
runtime={'status':'CPU_preflight_verified','slurm_job_id':os.environ['SLURM_JOB_ID'],
    'host':platform.node(),'python':platform.python_version(),'allocated_cpus':os.environ['SLURM_CPUS_PER_TASK'],
    'source_snapshot_manifest_sha256':sha(snapshot/'SHA256SUMS'),'inputs_sha256':sha(inventory),
    'software':{name:importlib.metadata.version(name) for name in ['torch','atomworks','biotite','lightning','peft']},
    'cuda_initialized':False,'purpose':'Native feature/frozen AE validation only; no denoiser, optimizer or samples'}
Path(os.environ['EXPERIMENTAL_RESOURCES'],'runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')
PY
set +e
/usr/bin/time -v -o "$RESOURCES/time.txt" "$PY" -m retro_gan.models.experimental_rfd4_training prepare \
  --source outputs/tools/rfd4-db115afc \
  --bundle checkpoints/joint-codesign/rfd4 \
  --manifest data/structure_reference/experimental_fragments_v1_45refolds/manifest.json \
  --manifest-sha256 76340909a3ec5a41bc44b31eb5e66167399449f85270ca87b8736cdafc5ea3aa \
  --output "$RUN" --threads 8
RESULT=$?
set -e
printf '%s\n' "$RESULT" > "$RESOURCES/native_exit_code.txt"
test "$RESULT" -eq 0 || exit "$RESULT"
"$PY" - <<'PY'
import json, os
from pathlib import Path
from retro_gan.models.experimental_rfd4_training import validate_prepared, checked
root=Path('outputs/experimental-rfd4-fragments-v1-prepared')
prepared=json.loads((root/'manifest.json').read_text())
inventory=json.loads(checked(prepared['evidence_manifest']).read_text())
protocol=json.loads(checked(prepared['study_protocol']).read_text())
validate_prepared(prepared,inventory,protocol)
rows=prepared['cases']+prepared['evaluation_cases']
for row in rows:
    assert json.loads((root/row['case_id']/'gate.json').read_text())==row
    checked({'path':str(root/row['cache']),'sha256':row['cache_sha256']})
    checked({'path':str(root/row['case_id']/'input.cif'),'sha256':row['input_cif_sha256']})
Path(os.environ['EXPERIMENTAL_RESOURCES'],'postcheck.json').write_text(json.dumps({
    'status':'five_actual_native_AE_gates_verified','case_ids':[r['case_id'] for r in rows],
    'train_groups':3,'validation_groups':1,'evaluation_groups':1,
    'scientific_training_executed':False,'generated_samples':0},indent=2)+'\n')
PY
