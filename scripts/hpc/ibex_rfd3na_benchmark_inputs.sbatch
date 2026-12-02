#!/bin/bash
#SBATCH --job-name=retro-rfd3-inputs
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rfd3-inputs-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export PYTHONPATH="$ROOT/outputs/source-audit/rfd3na-benchmark-bb607af9"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export TMPDIR="$ROOT/work/rfd3na/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd3na"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd3na" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
RUN="outputs/joint-rfd3na-benchmark-inputs-$SLURM_JOB_ID"
mkdir "$RUN"
sha256sum scripts/hpc/ibex_rfd3na_benchmark_inputs.sbatch \
  "$PYTHONPATH/retro_gan/models/joint_diffusion.py" > "$RUN/source-sha256.txt"
for mode in joint protein_only rna_only; do
  rna_length=129
  if [[ "$mode" == rna_only ]]; then rna_length=225; fi
  "$PY" -m retro_gan.models.joint_diffusion prepare --mode "$mode" \
    --parser-template configs/joint_codesign/upstream/AMP.pdb \
    --protein-length 585 --rna-length "$rna_length" --output "$RUN/$mode-prepared"
  /usr/bin/time -v "$PY" -m retro_gan.models.joint_diffusion preflight \
    --prepared "$RUN/$mode-prepared" --source outputs/tools/foundry-1acc43ad \
    --checkpoint checkpoints/joint-codesign/rfd3na/rfd3na-1190.ckpt \
    --checkpoint-receipt checkpoints/joint-codesign/rfd3na/manifest.json \
    --output "$RUN/$mode-preflight"
done
