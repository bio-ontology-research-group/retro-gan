#!/bin/bash
#SBATCH --job-name=retro-rfd3-production-validate
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rfd3-production-validate-%j.log
# CPU-only proposal. Requires a separate reviewed CPU-validation approval receipt.
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source-audit/rfd3-motif-zero-production-v3-review4"
SNAPSHOT_SHA=${1:?Reviewed source manifest SHA required}
ADDENDUM_SHA=${2:?Reviewed proposed active-addendum SHA required}
APPROVAL=${3:?Parent CPU-validation approval receipt path required}
APPROVAL_SHA=${4:?Parent CPU-validation approval receipt SHA required}
CONFIG="$SNAPSHOT/configs/joint_codesign/rfd3_motif_zero_runtime_addendum_v3.activation-proposal.json"
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=17 RFD3_LOW_MEMORY_MODE=0
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$ROOT/work/rfd3-production-validation/$SLURM_JOB_ID"
RUN="$ROOT/outputs/joint-rfd3-production-validation-v3-review4"
"$PY" - "$SNAPSHOT" "$SNAPSHOT_SHA" "$CONFIG" "$ADDENDUM_SHA" "$APPROVAL" "$APPROVAL_SHA" "$RUN" <<'PY'
from pathlib import Path
import hashlib,json,sys
root=Path(sys.argv[1]);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(root/'SHA256SUMS')==sys.argv[2]
for line in (root/'SHA256SUMS').read_text().splitlines():
    wanted,name=line.split('  ',1);p=root/name
    assert p.is_file() and not p.is_symlink() and sha(p)==wanted,name
assert sha(sys.argv[3])==sys.argv[4] and sha(sys.argv[5])==sys.argv[6]
approval=json.loads(Path(sys.argv[5]).read_text())
assert approval['status']=='parent_approved_cpu_validation_only'
assert approval['addendum_sha256']==sys.argv[4]
assert approval['wrapper_sha256']==sha(root/'scripts/run_rfd3_motif_zero_production.py')
assert not Path(sys.argv[7]).exists()
PY
mkdir -p "$TMPDIR"
mkdir "$RUN"
sha256sum "$SNAPSHOT/SHA256SUMS" "$CONFIG" "$APPROVAL" > "$RUN/launch-sha256.txt"
/usr/bin/time -v -o "$RUN/resource-time.txt" "$PY" "$SNAPSHOT/scripts/run_rfd3_motif_zero_production.py" validate \
 --addendum "$CONFIG" --addendum-sha256 "$ADDENDUM_SHA" --parent-activation "$APPROVAL" \
 --validation-output "$RUN/validation.json" > "$RUN/native-validation.log" 2>&1
# Aggregate process success alone must not label an incomplete gate ready.
"$PY" - "$RUN/validation.json" <<'PY'
from pathlib import Path
import json,sys
r=json.loads(Path(sys.argv[1]).read_text())
assert r['status']=='actual_cpu_validation_passed' and r['fixed_draws']==48
assert r['native_capacity_output_parsed'] and r['all48_native_input_receipts_and_files_verified']
assert not r['native_sampling_called'] and not r['registrations_created'] and not r['production_activated']
PY
