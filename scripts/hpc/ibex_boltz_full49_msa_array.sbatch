#!/bin/bash
# Submit only after parent reviews native49 preparation and original MSA pilot resources.
# First argument is the reviewed immutable mapping SHA256.
#SBATCH --job-name=retro-boltz-msa49
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --array=0-47%1
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/boltz-msa49-%A_%a.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
PLAN=configs/hpc/boltz_full49_msa_array_v1.json
PLAN_SHA=${1:?Reviewed mapping SHA256 required}
printf '%s  %s\n' "$PLAN_SHA" "$PLAN" | sha256sum --quiet -c -
SNAPSHOT="$ROOT/outputs/source/boltz-full49-native-msa-v1"
(cd "$SNAPSHOT" && echo '6814c1678416ca28afe2404348404518a6ab02ef18131e6be6e2bcf018e8eb12  SHA256SUMS' | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
export TMPDIR="$ROOT/work/boltz-full49-msa/array-$SLURM_JOB_ID"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH="$SNAPSHOT/src"
RUN=outputs/joint-boltz-full49-training-msa-v1
mkdir -p "$TMPDIR" "$RUN/resource"
PY="$ROOT/outputs/envs/boltz2-offline-v1/.pixi/envs/default/bin/python"
DISPATCHER=outputs/source/boltz-full49-msa-dispatch-v1/run_boltz_msa_array_case.py
"$PY" - "$PLAN" "$DISPATCHER" <<'PYVERIFY'
import hashlib,json,sys
from pathlib import Path
plan=json.loads(Path(sys.argv[1]).read_text());path=Path(sys.argv[2])
assert hashlib.sha256(path.read_bytes()).hexdigest()==plan['pinned_files'][str(path)]
PYVERIFY
gpu_uuid=$("$PY" - <<'PYGPU'
import torch
from retro_gan.models.embeddings import normalize_gpu_uuid
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert 'A100' in p.name and p.total_memory>=35_000_000_000
print(normalize_gpu_uuid(p.uuid))
PYGPU
)
nvidia-smi --id="$gpu_uuid" --query-gpu=timestamp,index,uuid,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "$RUN/resource/gpu-$SLURM_JOB_ID.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$RUN/resource/time-$SLURM_JOB_ID.txt" \
 "$PY" "$DISPATCHER" --plan "$PLAN" --case-index "$SLURM_ARRAY_TASK_ID"
