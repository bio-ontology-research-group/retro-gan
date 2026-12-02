#!/bin/bash
#SBATCH --job-name=retro-boltz-cli-prepare
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/boltz-cli-prepare-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source/boltz-cli-v2"
export TMPDIR="$ROOT/work/boltz-cli-v2/tmp/$SLURM_JOB_ID"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH="$SNAPSHOT/src"
mkdir -p "$TMPDIR"
(cd "$SNAPSHOT" && echo "ccb59e4a62d829a37adad7c1b2e85ff3272e4b1aeef687a868db96945e9c9e58  SHA256SUMS" | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
PY="$ROOT/outputs/envs/boltz2-offline-v1/.pixi/envs/default/bin/python"
"$PY" "$SNAPSHOT/scripts/audit_boltz_cli.py" \
 --worker "$SNAPSHOT/scripts/run_boltz_case.py" \
 --input data/structure_reference/boltz_panel_v1/inputs/train_a9d3ec82f5a81610.yaml \
 --settings "$SNAPSHOT/configs/joint_codesign/boltz_prediction_v1.json" --cache checkpoints/boltz2 \
 --output "outputs/boltz-preparation/native-cli-contract-$SLURM_JOB_ID.json"
"$PY" "$SNAPSHOT/scripts/run_boltz_panel.py" --phase prepare --selection all \
 --manifest data/structure_reference/boltz_panel_v1/manifest.json --cache checkpoints/boltz2 \
 --settings "$SNAPSHOT/configs/joint_codesign/boltz_prediction_v1.json" \
 --quality-policy "$SNAPSHOT/configs/joint_codesign/boltz_quality_filter_v1.json" \
 --output outputs/joint-boltz-panel-cli-v2
