#!/bin/bash
# One allocation avoids a same-user shared-node epilog between dependent stages.
#SBATCH --account=k10018
#SBATCH --partition=workq
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=retro-full-exclusive
#SBATCH --output=/scratch/project/k10018/retro-gan/logs/full-exclusive-%j.out
#SBATCH --error=/scratch/project/k10018/retro-gan/logs/full-exclusive-%j.err
set -euo pipefail
if [ "$#" -ne 5 ]; then echo 'Expected code-root, completed-loci.jsonl, new-output-root, model-directory, RT-profile' >&2; exit 2; fi
CODE_ROOT=$1
MEMBERS=$2
OUTPUT=$3
MODELS=$4
PROFILE=$5
test ! -e "$OUTPUT"
mkdir -p "$OUTPUT"
export TMPDIR=/scratch/project/k10018/retro-gan/tmp/${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "Starting combined harvest job ${SLURM_JOB_ID} on $(hostname)"
echo 'Same-user jobs on this node:'
squeue -h -u "$USER" -w "$SLURMD_NODENAME" -o '%i %j %T %N'
while read -r other_job; do
  if [ -n "$other_job" ] && [ "$other_job" != "$SLURM_JOB_ID" ]; then
    echo "Another same-user job occupies this node: $other_job; refusing shared cleanup risk" >&2
    exit 2
  fi
done < <(squeue -h -u "$USER" -w "$SLURMD_NODENAME" -o '%i')
sha256sum /etc/slurm/epilog.sh
/usr/bin/python3.11 --version
srun /usr/bin/time -v /usr/bin/python3.11 -u "$CODE_ROOT/scripts/hpc/recover_rt_loci.py" extract-spire \
  --loci "$MEMBERS" \
  --spire-tar /scratch/project/k10018/gspa-v3/family-evidence-spacedust68/work/step15_gtdb_spire/spire_representative_genomes.tar \
  --flank 10000 --output "$OUTPUT/loci"
echo 'Extraction succeeded; starting pooled RNA annotation and exact RT rescoring'
export EQ_SQSH_DIR=/scratch/project/k10018/retro-gan/env/rna-mount
srun /usr/bin/time -v /project/k10018/sw/sqsh/with-sqsh bash "$CODE_ROOT/scripts/hpc/run_rna_annotation.sh" \
  "$CODE_ROOT" "$OUTPUT/loci/candidate_loci.jsonl" "$MODELS" "$OUTPUT/annotation" "$PROFILE" "$SLURM_CPUS_PER_TASK" auto
