#!/bin/bash
# Submit with --dependency=afterany:<entire_array_id>:56952885 (existing no-MSA assessment).
# Arguments: reviewed assessment snapshot path, its SHA256SUMS digest, source array ID.
#SBATCH --job-name=retro-boltz-msa49-assess
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/boltz-msa49-assess-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT=${1:?Reviewed CPU assessment snapshot required}
SNAPSHOT_SHA=${2:?Reviewed snapshot manifest SHA256 required}
ARRAY_JOB_ID=${3:?Source whole-array job ID required}
(cd "$SNAPSHOT" && printf '%s  SHA256SUMS\n' "$SNAPSHOT_SHA" | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
export TMPDIR="$ROOT/work/boltz-full49-msa/assess-$SLURM_JOB_ID"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$ROOT/$SNAPSHOT/src"
mkdir -p "$TMPDIR"
RUN=outputs/joint-boltz-full49-training-msa-v1
mkdir -p "$RUN/resource"
if ! timeout 30s sacct -j "$ARRAY_JOB_ID" --format=JobID,State,Elapsed,MaxRSS,ExitCode -P > "$RUN/resource/array-accounting-$ARRAY_JOB_ID.txt" 2> "$RUN/resource/array-accounting-$ARRAY_JOB_ID.stderr"; then
 printf '%s\n' 'Scheduler accounting unavailable or timed out; actual prediction receipts remain authoritative.' > "$RUN/resource/array-accounting-$ARRAY_JOB_ID.unavailable"
fi
PY="$ROOT/outputs/envs/boltz2-offline-v1/.pixi/envs/default/bin/python"
/usr/bin/time -v -o "$RUN/resource/assessment-time-$SLURM_JOB_ID.txt" \
 "$PY" "$SNAPSHOT/scripts/report_boltz_training_msa_panel.py"
