#!/bin/bash
#SBATCH --job-name=retro-boltz-full49-assess
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/boltz-full49-assess-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source/boltz-cli-v2"
REPORTER="$ROOT/outputs/source/boltz-full49-report-v1/report_boltz_panel_outcomes.py"
export TMPDIR="$ROOT/work/boltz-cli-v2/assessment-tmp/$SLURM_JOB_ID"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$SNAPSHOT/src"
RUN=outputs/joint-boltz-panel-cli-v2
mkdir -p "$TMPDIR"
(cd "$SNAPSHOT" && echo "ccb59e4a62d829a37adad7c1b2e85ff3272e4b1aeef687a868db96945e9c9e58  SHA256SUMS" | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
echo "02939ac76f0f3467113521943859e8f33af69fac1238c9e97c6a3de1b1fef0c0  $REPORTER" | sha256sum --quiet -c -
PY="$ROOT/outputs/envs/boltz2-offline-v1/.pixi/envs/default/bin/python"
set +e
"$PY" "$SNAPSHOT/scripts/run_boltz_panel.py" --phase assess --selection all \
 --manifest data/structure_reference/boltz_panel_v1/manifest.json --cache checkpoints/boltz2 \
 --settings "$SNAPSHOT/configs/joint_codesign/boltz_prediction_v1.json" \
 --quality-policy "$SNAPSHOT/configs/joint_codesign/boltz_quality_filter_v1.json" --output "$RUN"
assessment_status=$?
set -e
"$PY" "$REPORTER" --manifest data/structure_reference/boltz_panel_v1/manifest.json \
 --root "$RUN" --policy "$SNAPSHOT/configs/joint_codesign/boltz_quality_filter_v1.json" \
 --assessment-exit-status "$assessment_status" --output "$RUN/all49_actual_outcomes.json"
exit "$assessment_status"
