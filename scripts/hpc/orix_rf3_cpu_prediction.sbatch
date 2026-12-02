#!/bin/bash
#SBATCH --job-name=retro-rf3-cpu-predict
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rf3-cpu-predict-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source/predictors-a924388"
CPU_SNAPSHOT="$ROOT/outputs/source/rf3-cpu-pilot-v1"
export TMPDIR="$ROOT/work/rf3-cpu/tmp/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rf3"
export LOCAL_DRIVE_MOUNT="$ROOT/work/rf3"
export FOUNDRY_DEVICE=cpu CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SNAPSHOT/src:$ROOT/outputs/envs/rf3-structure-deps"
unset LOCAL_MSA_DIRS
mkdir -p "$TMPDIR"
(cd "$SNAPSHOT" && echo 'd0dfacfee7e1bdd11f0d10b4777bb117b90299d4db2842ff3bf2514f501260c8  SHA256SUMS' | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
# The CPU entrypoint snapshot checksum is bound by the reviewed launcher.
cd "$CPU_SNAPSHOT"
echo "386aa330257588aaab0598c1f48428ba88ab509ba257ba0ac339344a2258fab8  SHA256SUMS" | sha256sum --quiet -c -
sha256sum --quiet -c SHA256SUMS
cd "$ROOT"
PY="$ROOT/outputs/envs/rfd3na/.pixi/envs/default/bin/python"
RUN="outputs/joint-rf3-cpu-pilot-$SLURM_JOB_ID"
/usr/bin/time -v -o "logs/rf3-cpu-time-$SLURM_JOB_ID.txt" \
 "$PY" "$CPU_SNAPSHOT/run_rf3_cpu_pilot.py" \
 --helper "$SNAPSHOT/scripts/run_rf3_evaluator.py" \
 --source outputs/tools/foundry-1acc43ad --bundle checkpoints/joint-codesign/rf3 \
 --prepared outputs/joint-rf3-input-orix-v1 \
 --input data/structure_reference/transfer_panel_v1/Ec83_development/native_binary.yaml \
 --settings "$SNAPSHOT/configs/joint_codesign/rf3_evaluation_v1.json" --output "$RUN"
