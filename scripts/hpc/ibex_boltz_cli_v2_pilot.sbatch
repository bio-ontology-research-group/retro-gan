#!/bin/bash
#SBATCH --job-name=retro-boltz-cli-pilot
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/boltz-cli-pilot-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source/boltz-cli-v2"
export TMPDIR="$ROOT/work/boltz-cli-v2/tmp/$SLURM_JOB_ID"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH="$SNAPSHOT/src"
RUN=outputs/joint-boltz-panel-cli-v2
mkdir -p "$TMPDIR" "$RUN/resource"
(cd "$SNAPSHOT" && echo "ccb59e4a62d829a37adad7c1b2e85ff3272e4b1aeef687a868db96945e9c9e58  SHA256SUMS" | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
PY="$ROOT/outputs/envs/boltz2-offline-v1/.pixi/envs/default/bin/python"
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
 "$PY" "$SNAPSHOT/scripts/run_boltz_panel.py" --phase predict --selection pilot \
 --manifest data/structure_reference/boltz_panel_v1/manifest.json --cache checkpoints/boltz2 \
 --settings "$SNAPSHOT/configs/joint_codesign/boltz_prediction_v1.json" \
 --quality-policy "$SNAPSHOT/configs/joint_codesign/boltz_quality_filter_v1.json" --output "$RUN"
# The panel intentionally aggregates failures. Pilot qualification must fail closed.
"$PY" - "$RUN" <<'PYCHECK'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])/'cases/train_a9d3ec82f5a81610'
receipt=json.loads((root/'execution.json').read_text())
if receipt['status']!='completed':raise SystemExit('Pilot failed; no resource qualification')
base='boltz_results_train_a9d3ec82f5a81610/predictions/train_a9d3ec82f5a81610/'
for name in ['train_a9d3ec82f5a81610_model_0.cif','confidence_train_a9d3ec82f5a81610_model_0.json','plddt_train_a9d3ec82f5a81610_model_0.npz']:
 relative=base+name;path=root/relative
 if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=receipt['artifacts'].get(relative,{}).get('sha256'):
  raise SystemExit('Pilot output missing or checksum mismatch: '+name)
print('Actual pilot prediction completed; all required artifact hashes verified')
PYCHECK
