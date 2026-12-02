#!/bin/bash
#SBATCH --account=k10018
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=retro-rt-loci
#SBATCH --output=/scratch/project/k10018/retro-gan/logs/rt-loci-%j.out
#SBATCH --error=/scratch/project/k10018/retro-gan/logs/rt-loci-%j.err
set -euo pipefail
if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then echo 'Expected code-root, RT-hits.tsv, new-output-root, optional mode' >&2; exit 2; fi
CODE_ROOT=$1
HITS=$2
OUTPUT=$3
export TMPDIR=/scratch/project/k10018/retro-gan/tmp/${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export EQ_SQSH_DIR=/scratch/project/k10018/retro-gan/env/pyhmmer-mount
echo "Starting job ${SLURM_JOB_ID} on $(hostname) with selective pyhmmer mount"
[ -f "$EQ_SQSH_DIR/mounts.tsv" ] || { echo "Missing project-specific mount list" >&2; exit 2; }
srun /project/k10018/sw/sqsh/with-sqsh bash "$CODE_ROOT/scripts/hpc/run_rt_loci.sh" \
  "$CODE_ROOT" "$HITS" "$OUTPUT" "$SLURM_CPUS_PER_TASK" "${4:-all}"
