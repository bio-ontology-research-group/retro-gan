#!/bin/bash
#SBATCH --job-name=retro-boltz-full49-native-msa
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/boltz-full49-native-msa-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source/boltz-full49-native-msa-v1"
export TMPDIR="$ROOT/work/boltz-full49-native-msa/tmp/$SLURM_JOB_ID"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH="$SNAPSHOT/src"
mkdir -p "$TMPDIR"
(cd "$SNAPSHOT" && echo '6814c1678416ca28afe2404348404518a6ab02ef18131e6be6e2bcf018e8eb12  SHA256SUMS' | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
echo 'ad6dffb4873e97035bba245503f83ed911f717aa8cc156d953a8c59b3bb2c75a  data/structure_reference/boltz_full49_train_msa_v1/manifest.json' | sha256sum --quiet -c -
echo 'acff7537c22e0440cc00ff20a7afdcc4b024b125b9c1b79b5cb770eb277c9b63  configs/joint_codesign/boltz_full49_training_msa_condition_v1.json' | sha256sum --quiet -c -
PY="$ROOT/outputs/envs/boltz2-offline-v1/.pixi/envs/default/bin/python"
/usr/bin/time -v -o "logs/boltz-full49-native-msa-time-$SLURM_JOB_ID.txt" \
 "$PY" "$SNAPSHOT/scripts/prepare_boltz_native_msa_panel.py" \
 --manifest data/structure_reference/boltz_full49_train_msa_v1/manifest.json \
 --source-panel data/structure_reference/boltz_panel_v1/manifest.json \
 --output outputs/joint-boltz-full49-training-msa-v1 \
 --settings "$SNAPSHOT/configs/joint_codesign/boltz_prediction_v1.json" --cache checkpoints/boltz2
