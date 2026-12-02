#!/bin/bash
#SBATCH --job-name=retro-joint-check
#SBATCH --partition=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/joint-check-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/rfd3na/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd3na"
export PYTHONPATH="$ROOT/outputs/source-audit/joint-pilots-orix-v1"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
outputs/envs/rfd3na/.pixi/envs/default/bin/python - <<'PY'
import hashlib,json,os
from pathlib import Path
import torch,rfd3na
root=Path.cwd(); snap=Path(os.environ['PYTHONPATH'])
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
for f,h in json.loads((snap/'source-sha256.json').read_text()).items():assert sha(snap/f)==h,f
for f,h in {'rfd3na/rfd3na-1190.ckpt':'e8802fbc008cb4cf5a9a04985a331fb068288bdd9a5fcc6deb0861b09699039a','rfd4/model.safetensors':'5b549dd61adb2f6c6b5cb95bda13f40f5e31556b4e6c755edc0ca6f011c68fb0'}.items():assert sha(root/'checkpoints/joint-codesign'/f)==h,f
p=root/'outputs/joint-rfd3na-preflight-432701/receipt.json'; a=json.loads(p.read_text())
assert a['status']=='passed' and a['native_polymer_residues']=={'protein':80,'rna':40}
assert a['fixture_atoms_retained']==a['fixed_sequence_atoms']==a['fixed_coordinate_atoms']==0
b=json.loads((root/'outputs/joint-rfd4-preflight-432730/receipt.json').read_text())
assert b['status']=='passed'
assert sha(root/'outputs/joint-rfd4-preflight-432730/input.cif')==b['input_sha256']
assert not torch.cuda.is_initialized()
result={'status':'passed','source_manifest_sha256':sha(snap/'source-sha256.json'),'checkpoints_verified':True,'rfd3na_preflight_sha256':sha(p),'rfd4_preflight_sha256':sha(root/'outputs/joint-rfd4-preflight-432730/receipt.json'),'cuda_initialized':False}
out=root/f'outputs/joint-pilot-filecheck-{os.environ["SLURM_JOB_ID"]}.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
PY
outputs/envs/rfd4/.pixi/envs/default/bin/python - <<'PY'
import torch,rfproteina
from retro_gan.models.joint_rfd4_run import consume_loaded_model_overrides
assert not torch.cuda.is_initialized()
print('Frozen RFD4 runner import passed; CUDA uninitialized')
PY
