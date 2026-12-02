#!/bin/bash
#SBATCH --job-name=retro-rfd3na-full
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rfd3na-full-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
PREFLIGHT_RECEIPT=outputs/joint-rfd3na-benchmark-inputs-56941797/joint-preflight/receipt.json
SNAPSHOT="$ROOT/outputs/source-audit/rfd3na-benchmark-bb607af9"
# Content-pinned CPU input/source gate; no model load or changed sampling.
python3 - <<'PYGATE'
from pathlib import Path
import hashlib,json
expected={'outputs/source-audit/rfd3na-benchmark-bb607af9/retro_gan/__init__.py': 'fd6f464e2cb861908c4c7a30c99525eb206d2c89f180c900d91c98140de07dd1', 'outputs/source-audit/rfd3na-benchmark-bb607af9/retro_gan/models/__init__.py': '46048ec38e0281139113f9e8b2e9b2c94824bdcb9bd5c7ac48a823fa7a6e6524', 'outputs/source-audit/rfd3na-benchmark-bb607af9/retro_gan/models/joint_diffusion.py': 'bb607af9a8c16a0bcd7944090dbbec8208f5eaf98c52fca121abfcd83965106f', 'outputs/joint-rfd3na-benchmark-inputs-56941797/joint-prepared/case.json': 'd9c49fb43fb793132c49330cd63803a16cf2901c5c586c18ea515753954ebd9a', 'outputs/joint-rfd3na-benchmark-inputs-56941797/joint-prepared/input.json': 'dbf7a0787e935bc5f1f625e411a1b909728331e6fd6cb2454831c4863a835f8b', 'outputs/joint-rfd3na-benchmark-inputs-56941797/joint-prepared/manifest.json': '45ce083b66f235dee71861755f87e8bd9232083231ce75175b09992d2f704885', 'outputs/joint-rfd3na-benchmark-inputs-56941797/joint-prepared/parser_template.pdb': '4b5328104654b306f1e48e18f2305760d07f5d8ee9b798107df0760b259d5c95', 'outputs/joint-rfd3na-benchmark-inputs-56941797/joint-preflight/receipt.json': '973a8ec861d81e10228bd3a2cd736b6e46ba101b71ddb9e5ddbcc9dca7cc1525', 'checkpoints/joint-codesign/rfd3na/manifest.json': '597131eb6ad0277e5cb1b693c997f51fe0febd8931907445d2de612720f6d923'}
for name,digest in expected.items():
 assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
x=json.loads(Path('outputs/joint-rfd3na-benchmark-inputs-56941797/joint-preflight/receipt.json').read_text())
assert x['status']=='passed' and x['native_polymer_residues']=={'protein':585,'rna':129}
assert x['total_residues']==714 and x['fixture_atoms_retained']==0
assert x['fixed_coordinate_atoms']==0 and x['fixed_sequence_atoms']==0
assert all(c['fixed_coordinate_atoms']==0 and c['fixed_sequence_atoms']==0 for c in x['chain_conditioning_masks'])
assert x['de_novo_source_components']==['129R','585P']
assert x['checkpoint']['sha256']=='e8802fbc008cb4cf5a9a04985a331fb068288bdd9a5fcc6deb0861b09699039a'
print('Frozen585protein129RNA all-free input, excluded fixture and checkpoint receipt verified.')
PYGATE
export PYTHONPATH="$SNAPSHOT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$ROOT/work/rfd3na/tmp/$SLURM_JOB_ID" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd3na"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd3na"
export TORCH_HOME="$XDG_CACHE_HOME/torch" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
RUN="outputs/joint-rfd3na-full-$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
mkdir "$RUN"
sha256sum scripts/hpc/ibex_rfd3na_full_pilot.sbatch \
  "$SNAPSHOT/retro_gan/models/joint_diffusion.py" "$PREFLIGHT_RECEIPT" > "$RUN/source-sha256.txt"
gpu_uuid=$("$PY" - <<'PY'
import torch
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert 'A100' in p.name and p.total_memory>=40_000_000_000, (p.name,p.total_memory)
import re
uuid = str(p.uuid).removeprefix('GPU-')
assert re.fullmatch(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', uuid)
print('GPU-'+uuid.lower())
PY
)
nvidia-smi --id="$gpu_uuid" --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$RUN/gpu.csv"
nvidia-smi --id="$gpu_uuid" --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total \
  --format=csv -l 2 > "$RUN/gpu-utilization.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$RUN/resource-time.txt" "$PY" -m retro_gan.models.joint_diffusion run \
  --prepared outputs/joint-rfd3na-benchmark-inputs-56941797/joint-prepared \
  --source outputs/tools/foundry-1acc43ad \
  --checkpoint checkpoints/joint-codesign/rfd3na/rfd3na-1190.ckpt \
  --checkpoint-receipt checkpoints/joint-codesign/rfd3na/manifest.json \
  --preflight-receipt "$PREFLIGHT_RECEIPT" \
  --output "$RUN/design" --seed 17 --samples 1 --steps 200
