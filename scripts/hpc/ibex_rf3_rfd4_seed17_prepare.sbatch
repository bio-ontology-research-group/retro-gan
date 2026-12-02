#!/bin/bash
#SBATCH --job-name=retro-rf3-rfd4-prepare
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rf3-rfd4-prepare-%j.log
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
export CUDA_VISIBLE_DEVICES=""
mkdir -p outputs/rf3-generated-preparation
/usr/bin/time -v -o "outputs/rf3-generated-preparation/prepare-$SLURM_JOB_ID.txt" \
 "$PY" "$RUNNER" --phase prepare --source outputs/tools/foundry-1acc43ad \
 --bundle checkpoints/joint-codesign/rf3 --input "$INPUT" --name "$NAME" --output "$RUN" --settings "$SETTINGS"
"$PY" - "$RUN/prepared.json" <<'PYGATE'
import json,sys
p=json.load(open(sys.argv[1]));a=p['native_parser_audit']
assert p['status']=='CPU_input_gate_passed' and p['checkpoint_loaded'] is False
assert a['sequence_only'] and a['templates'] is False and a['ground_truth_conformers'] is False
assert a['chains']['A']['residues']==585 and a['chains']['B']['residues']==129
assert a['chains']['A']['sha256']=='52723d2f0837be0978a12027aa3a809e835dc206007355ba0a40dddedab5febc'
assert a['chains']['B']['sha256']=='04391c298882f8f978bb7daadb206f061db37306f982de69498c48b23324713a'
print('Native RF3 sequence-only gate passed for original585aa/129nt seed17 draw')
PYGATE
