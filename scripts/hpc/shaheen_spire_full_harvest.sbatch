#!/bin/bash
#SBATCH --account=k10018
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=retro-full-loci
#SBATCH --output=/scratch/project/k10018/retro-gan/logs/full-loci-%j.out
#SBATCH --error=/scratch/project/k10018/retro-gan/logs/full-loci-%j.err
set -euo pipefail
if [ "$#" -ne 3 ]; then echo 'Expected code-root, completed-member-directory, new-output-root' >&2; exit 2; fi
export TMPDIR=/scratch/project/k10018/retro-gan/tmp/${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export EQ_SQSH_DIR=/scratch/project/k10018/retro-gan/env/pyhmmer-mount
echo "Starting full harvest job ${SLURM_JOB_ID} on $(hostname)"
srun /project/k10018/sw/sqsh/with-sqsh bash "$1/scripts/hpc/run_spire_full_harvest.sh" \
  "$1" "$2" "$3" "$SLURM_CPUS_PER_TASK"
