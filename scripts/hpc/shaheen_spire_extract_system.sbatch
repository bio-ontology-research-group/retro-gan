#!/bin/bash
#SBATCH --account=k10018
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --job-name=retro-extract-system
#SBATCH --output=/scratch/project/k10018/retro-gan/logs/extract-system-%j.out
#SBATCH --error=/scratch/project/k10018/retro-gan/logs/extract-system-%j.err
set -euo pipefail
if [ "$#" -ne 3 ]; then echo 'Expected code-root, completed-loci.jsonl, new-output-directory' >&2; exit 2; fi
export TMPDIR=/scratch/project/k10018/retro-gan/tmp/${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "Starting system-Python extraction job ${SLURM_JOB_ID} on $(hostname)"
/usr/bin/python3.11 --version
srun /usr/bin/time -v /usr/bin/python3.11 -u "$1/scripts/hpc/recover_rt_loci.py" extract-spire \
  --loci "$2" \
  --spire-tar /scratch/project/k10018/gspa-v3/family-evidence-spacedust68/work/step15_gtdb_spire/spire_representative_genomes.tar \
  --flank 10000 --output "$3"
