#!/bin/bash
#SBATCH --job-name=retro-rfd4-h100
#SBATCH --partition=batch-h100
#SBATCH --qos=batch
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rfd4-full-h100-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
PREPARED=outputs/joint-benchmark-inputs-56941647/joint
SNAPSHOT="$ROOT/outputs/source-audit/rfd4-corrected-baseline-v2"
# Verify exact reviewed project snapshot and portable CPU gate, without reloading weights.
python3 - "$SNAPSHOT" "$PREPARED" <<'PYGATE'
import hashlib,json,sys
from pathlib import Path
snapshot,prepared=map(Path,sys.argv[1:])
expected={'joint_retron.py': '93315c9c6b657248a703eb77ef687d1b2953834b23d11d2c424b30f80ba5a071', 'retro_gan/__init__.py': 'fd6f464e2cb861908c4c7a30c99525eb206d2c89f180c900d91c98140de07dd1', 'retro_gan/models/__init__.py': '46048ec38e0281139113f9e8b2e9b2c94824bdcb9bd5c7ac48a823fa7a6e6524', 'retro_gan/models/joint_diffusion.py': 'bb607af9a8c16a0bcd7944090dbbec8208f5eaf98c52fca121abfcd83965106f', 'retro_gan/models/joint_rfd4.py': '35dccaa30f5f0bbdb5eda86650d8e8b821ad0102faa28f731dd7556bba82899d', 'retro_gan/models/joint_rfd4_invariance.py': '54d40c9a058083159b4acbb7225032be23c00ad0bd984e9624ecaa90a64dda65', 'retro_gan/models/joint_rfd4_run.py': '40e097c8df143aa5a5e5b62518dcd95baaef06563a1e162ecdb0d543cca67e51', 'smoke_joint_rfd4_runtime_config.py': '0099a6e6ab9afa0b9d07d499923b18b3227280ed361422571467b03c5cfee899', 'source-sha256.json': 'c4366e09618e47a91926fc05a6baa26971717a9cb0be062ed7f98f44b7a22667'}
for relative,digest in expected.items():
 assert hashlib.sha256((snapshot/relative).read_bytes()).hexdigest()==digest,relative
assert hashlib.sha256((prepared/'receipt.json').read_bytes()).hexdigest()=='6bc53b1147ba0c6829eeb12f07100c99bd387403ba3e3733623eeca4f82f3cd8'
x=json.loads((prepared/'receipt.json').read_text())
assert x['status']=='passed' and x['expected_polymers']=={'protein':585,'rna':129}
assert hashlib.sha256((prepared/'input.cif').read_bytes()).hexdigest()==x['input_sha256']=='aeb71c630c3f5cc4157137abc71a9b7a1ab485d907c5b72684e21989539af551'
assert set(x['invariance_audit']['encoder_invariance'])=={'conditioning','sequence_representation','pair_representation'}
assert all(v['exactly_equal'] and v['max_absolute_difference']==0 for v in x['invariance_audit']['encoder_invariance'].values())
print('Frozen source, 585-aa/129-nt input and CPU invariance receipt verified.')
PYGATE
export PYTHONPATH="$SNAPSHOT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$ROOT/work/rfd4/tmp/$SLURM_JOB_ID" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd4"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4"
export TORCH_HOME="$XDG_CACHE_HOME/torch" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY="$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python"
RUN="outputs/joint-rfd4-full-$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
mkdir "$RUN"
sha256sum scripts/hpc/orix_rfd4_full_h100_pilot.sbatch "$SNAPSHOT/retro_gan/models/joint_rfd4_run.py" \
  "$SNAPSHOT/retro_gan/models/joint_rfd4.py" "$SNAPSHOT/retro_gan/models/joint_rfd4_invariance.py" \
  "$SNAPSHOT/retro_gan/models/joint_diffusion.py" "$PREPARED/receipt.json" "$PREPARED/input.cif" > "$RUN/source-sha256.txt"
gpu_uuid=$("$PY" - <<'PY'
import torch
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert 'H100' in p.name and p.total_memory>=70_000_000_000, (p.name,p.total_memory)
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
/usr/bin/time -v -o "$RUN/resource-time.txt" "$PY" -m retro_gan.models.joint_rfd4_run run \
  --source outputs/tools/rfd4-db115afc \
  --bundle checkpoints/joint-codesign/rfd4 \
  --prepared "$PREPARED" --output "$RUN/design" --seed 17 --samples 1
