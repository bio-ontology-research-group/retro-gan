#!/bin/bash
#SBATCH --job-name=retro-joint-inputs
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/joint-inputs-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export PYTHONPATH="$ROOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$ROOT/work/rfd4/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd4"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4"
export TORCH_HOME="$XDG_CACHE_HOME/torch" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY="$ROOT/outputs/envs/rfd4-cached-v2/.pixi/envs/default/bin/python"
RUN="outputs/joint-benchmark-inputs-$SLURM_JOB_ID"
mkdir "$RUN"
sha256sum scripts/hpc/ibex_joint_benchmark_inputs.sbatch \
  src/retro_gan/models/joint_benchmark_inputs.py src/retro_gan/models/joint_rfd4.py \
  src/retro_gan/models/joint_rfd4_invariance.py data/structure_reference/joint_parser_templates_v1/* > "$RUN/source-sha256.txt"
for case in joint protein rna; do
  case "$case" in
    joint) protein_length=585; rna_length=129 ;;
    protein) protein_length=585; rna_length=0 ;;
    rna) protein_length=0; rna_length=225 ;;
  esac
  /usr/bin/time -v "$PY" -m retro_gan.models.joint_benchmark_inputs \
    --source outputs/tools/rfd4-db115afc --bundle checkpoints/joint-codesign/rfd4 \
    --fixtures data/structure_reference/joint_parser_templates_v1 \
    --output "$RUN/$case" --protein-length "$protein_length" --rna-length "$rna_length" --threads 8
done
