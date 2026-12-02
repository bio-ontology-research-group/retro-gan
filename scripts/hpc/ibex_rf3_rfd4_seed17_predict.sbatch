#!/bin/bash
#SBATCH --job-name=retro-rf3-rfd4-predict
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --nodelist=gpu108-09-l
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rf3-rfd4-predict-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source-audit/rf3-transfer-controls-54e03bfd"
(cd "$SNAPSHOT" && echo 'ad5710a509aca3b2f4555548398af7775ae172bc5942d610584aaf44aa14c43a  SHA256SUMS' | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
MANIFEST=data/structure_reference/rf3_rfd4_seed17_final_v1/manifest.json
MANIFEST_SHA=${1:?Reviewed input manifest SHA256 required}
printf '%s  %s\n' "$MANIFEST_SHA" "$MANIFEST" | sha256sum --quiet -c -
INPUT=data/structure_reference/rf3_rfd4_seed17_final_v1/sequence_input.json
printf '%s  %s\n' '7b8ef2656a5794966a1dfc2e0d0a959ff4f1f0616bb2dc0e903c7ff7506e0579' "$INPUT" | sha256sum --quiet -c -
export TMPDIR="$ROOT/work/rf3-rfd4-seed17/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rf3" LOCAL_DRIVE_MOUNT="$ROOT/work/rf3-rfd4-seed17"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SNAPSHOT/src:$ROOT/outputs/envs/rf3-structure-deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
unset LOCAL_MSA_DIRS FOUNDRY_DEVICE
mkdir -p "$TMPDIR"
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
RUN=outputs/joint-rf3-rfd4-seed17-v1
RUNNER="$SNAPSHOT/scripts/run_rf3_evaluator.py"
SETTINGS="$SNAPSHOT/configs/joint_codesign/rf3_evaluation_v1.json"
NAME=rfd4_length_a3466609b01fd31f_seed17
# Submit only after reviewed CPU gate; node previously verified with actual A10080GB.
mkdir -p "$RUN/resource"
gpu_uuid=$("$PY" - <<'PYGPU'
import torch
from retro_gan.models.embeddings import normalize_gpu_uuid
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert 'A100' in p.name and p.total_memory>=75_000_000_000,(p.name,p.total_memory)
print(normalize_gpu_uuid(p.uuid))
PYGPU
)
nvidia-smi --id="$gpu_uuid" --query-gpu=timestamp,index,uuid,name,utilization.gpu,memory.used,memory.total --format=csv -l 2 > "$RUN/resource/gpu-$SLURM_JOB_ID.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
# Reference CIF is intentionally absent from prediction arguments.
/usr/bin/time -v -o "$RUN/resource/time-$SLURM_JOB_ID.txt" \
 "$PY" "$RUNNER" --phase predict --source outputs/tools/foundry-1acc43ad \
 --bundle checkpoints/joint-codesign/rf3 --input "$INPUT" --name "$NAME" --output "$RUN" --settings "$SETTINGS"
"$PY" - "$RUN" <<'PYCHECK'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);e=json.loads((root/'execution.json').read_text())
assert e['status']=='completed' and e['reference_coordinates_provided_to_model'] is False
for name,digest in e['artifact_hashes'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
print('Actual sequence-only prediction completed; all native artifact hashes verified')
PYCHECK
