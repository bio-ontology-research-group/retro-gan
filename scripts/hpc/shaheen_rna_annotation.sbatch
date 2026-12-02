#!/bin/bash
#SBATCH --account=k10018
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=retro-rna
#SBATCH --output=/scratch/project/k10018/retro-gan/logs/rna-%j.out
#SBATCH --error=/scratch/project/k10018/retro-gan/logs/rna-%j.err
set -euo pipefail
if [ "$#" -lt 5 ] || [ "$#" -gt 6 ]; then echo 'Expected code-root, loci.jsonl, model-directory, new-output-root, RT-profile, optional CM Z (Mb or auto)' >&2;exit 2;fi
export TMPDIR=/scratch/project/k10018/retro-gan/tmp/${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export EQ_SQSH_DIR=/scratch/project/k10018/retro-gan/env/rna-mount
srun /project/k10018/sw/sqsh/with-sqsh bash "$1/scripts/hpc/run_rna_annotation.sh" \
 "$1" "$2" "$3" "$4" "$5" "$SLURM_CPUS_PER_TASK" "${6:-10}"
