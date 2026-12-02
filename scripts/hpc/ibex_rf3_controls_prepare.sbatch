#!/bin/bash
#SBATCH --job-name=retro-rf3-prepare
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rf3-controls-prepare-%A_%a.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source-audit/rf3-transfer-controls-54e03bfd"
printf '%s  %s\n' 'ad5710a509aca3b2f4555548398af7775ae172bc5942d610584aaf44aa14c43a' "$SNAPSHOT/SHA256SUMS" | sha256sum -c -
(cd "$SNAPSHOT" && sha256sum -c SHA256SUMS)
export TMPDIR="$ROOT/work/rf3-transfer/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rf3"
export LOCAL_DRIVE_MOUNT="$ROOT/work/rf3-transfer"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SNAPSHOT/src:$ROOT/outputs/envs/rf3-structure-deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
unset LOCAL_MSA_DIRS
mkdir -p "$TMPDIR"
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
RUN=outputs/joint-rf3-transfer-panel-v1
RUNNER="$SNAPSHOT/scripts/run_rf3_transfer_panel.py"
SETTINGS="$SNAPSHOT/configs/joint_codesign/rf3_evaluation_v1.json"
export CUDA_VISIBLE_DEVICES=""
# Prepare on IBEX against the exact checkpoint stat used by prediction.
/usr/bin/time -v -o "$TMPDIR/prepare-time.txt" "$PY" "$RUNNER" prepare --output "$RUN" --settings "$SETTINGS"
"$PY" - "$RUN" <<'PYGATE'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); plan=json.loads((root/'plan.json').read_text())
summary=json.loads((root/'preparation_summary.json').read_text())
assert plan['new_prediction_count']==6 and len(plan['cases'])==7
assert len(summary['cases'])==7 and summary['status_counts']=={'assessed':1,'prepared':6},summary['status_counts']
for row in plan['cases'][1:]:
 name=row['case_id']
 attempt=json.loads((root/'attempts'/f'{name}.prepare.json').read_text())
 prepared=json.loads((root/'cases'/name/'prepared.json').read_text())
 assert attempt['status']=='completed' and attempt['returncode']==0,(name,attempt)
 assert prepared['status']=='CPU_input_gate_passed',(name,prepared['status'])
 assert prepared['native_parser_audit']['sequence_only'] is True
print('All six native input gates passed; Ec83 GPU result reused unchanged.')
PYGATE
mkdir -p "$RUN/resource"
cp "$TMPDIR/prepare-time.txt" "$RUN/resource/prepare-$SLURM_JOB_ID.txt"
