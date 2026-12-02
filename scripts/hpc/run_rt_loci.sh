#!/bin/bash
# Run both phases inside ONE existing software mount namespace.
set -euo pipefail
CODE_ROOT=$1
HITS=$2
OUTPUT=$3
CPUS=$4
MODE=${5:-all}
PYTHON=/project/k10018/sw/envs/pyhmmer/bin/python
if [ "$MODE" = all ]; then
  "$PYTHON" -u "$CODE_ROOT/scripts/hpc/recover_rt_loci.py" members \
    --duckdb /project/k10018/sw/bin/duckdb \
    --gene-directory /scratch/project/k10018/gspa-v3/gspa-v8.0/work/all_v8_genes \
    --gene-glob 'spire_s*.parquet' --hits "$HITS" --cpus "$CPUS" \
    --limit 100 --output "$OUTPUT/members"
elif [ "$MODE" = extract-only ]; then
  [ -f "$OUTPUT/members/summary.json" ] || { echo 'Missing successful member-stage summary' >&2; exit 2; }
else
  echo 'Mode must be all or extract-only' >&2; exit 2
fi
"$PYTHON" -u "$CODE_ROOT/scripts/hpc/recover_rt_loci.py" extract-spire \
  --loci "$OUTPUT/members/pilot_loci.jsonl" \
  --spire-tar /scratch/project/k10018/gspa-v3/family-evidence-spacedust68/work/step15_gtdb_spire/spire_representative_genomes.tar \
  --flank 10000 --output "$OUTPUT/loci-${SLURM_JOB_ID}"
