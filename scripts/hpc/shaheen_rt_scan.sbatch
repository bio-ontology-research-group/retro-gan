#!/bin/bash
#SBATCH --account=k10018
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=retro-rt-scan
#SBATCH --output=/scratch/project/k10018/retro-gan/logs/rt-scan-%j.out
#SBATCH --error=/scratch/project/k10018/retro-gan/logs/rt-scan-%j.err
set -euo pipefail
# Usage: sbatch this.sbatch <code-root> <profile.hmm> <protein.faa> <new-output-dir>
if [ "$#" -ne 4 ]; then
  echo 'Expected code-root, HMM, FASTA and output directory' >&2
  exit 2
fi
CODE_ROOT=$1
PROFILE=$2
PROTEINS=$3
OUTPUT=$4
export TMPDIR=/scratch/project/k10018/retro-gan/tmp/${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export EQ_SQSH_DIR=/scratch/project/k10018/retro-gan/env/pyhmmer-mount
echo "Starting job ${SLURM_JOB_ID} on $(hostname) with selective pyhmmer mount"
[ -f "$EQ_SQSH_DIR/mounts.tsv" ] || { echo "Missing project-specific mount list" >&2; exit 2; }
srun /project/k10018/sw/sqsh/with-sqsh \
  /project/k10018/sw/envs/pyhmmer/bin/python -u \
  "$CODE_ROOT/scripts/hpc/scan_retron_rt.py" \
  --hmm "$PROFILE" --fasta "$PROTEINS" --output "$OUTPUT" \
  --cpus "${SLURM_CPUS_PER_TASK}"
