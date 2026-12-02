#!/bin/bash
#SBATCH --job-name=retro-rf3-rfd4-assess
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rf3-rfd4-assess-%j.log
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
# Submit afterany on the one GPU prediction; preserve failure if it cannot finish.
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$RUN/resource"
if ! "$PY" - "$RUN" <<'PYSTATUS'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);p=root/'execution.json'
e=json.loads(p.read_text()) if p.exists() else {'status':'missing_prediction'}
if e['status']!='completed':
 out=root/'assessment_status.json'
 with out.open('x') as f:json.dump({'status':'prediction_failed_or_incomplete','prediction_status':e['status'],'diagnostic_denominator':1,'no_substitute_draw':True},f,indent=2)
 raise SystemExit(1)
PYSTATUS
then
 echo 'Prediction unavailable; failure retained without structural metrics.'
 exit 0
fi
REFERENCE=outputs/joint-rfd4-full-56953435/design/native/inference_samples/input/input_generated.cif
printf '%s  %s\n' '21507939a5e160ae0b4609863c14af3e7c4e0fe24f35129d944ef98425f0b149' "$REFERENCE" | sha256sum --quiet -c -
/usr/bin/time -v -o "$RUN/resource/assessment-time-$SLURM_JOB_ID.txt" \
 "$PY" "$RUNNER" --phase assess --source outputs/tools/foundry-1acc43ad \
 --bundle checkpoints/joint-codesign/rf3 --input "$INPUT" --name "$NAME" --output "$RUN" --settings "$SETTINGS" \
 --reference-structure "$REFERENCE" --reference-protein-chain A --reference-rna-chain B \
 --reference-protein-offset 0 --reference-rna-offset 0
