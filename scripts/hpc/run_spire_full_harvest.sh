#!/bin/bash
# Export the already discovered members and recover them in one archive pass.
set -euo pipefail
CODE_ROOT=$1
MEMBERS=$2
OUTPUT=$3
CPUS=$4
PYTHON=/project/k10018/sw/envs/pyhmmer/bin/python
"$PYTHON" -u "$CODE_ROOT/scripts/hpc/recover_rt_loci.py" export-members \
  --members "$MEMBERS" --duckdb /project/k10018/sw/bin/duckdb \
  --cpus "$CPUS" --expected-count 5518 --output "$OUTPUT/members"
"$PYTHON" -u "$CODE_ROOT/scripts/hpc/recover_rt_loci.py" extract-spire \
  --loci "$OUTPUT/members/all_loci.jsonl" \
  --spire-tar /scratch/project/k10018/gspa-v3/family-evidence-spacedust68/work/step15_gtdb_spire/spire_representative_genomes.tar \
  --flank 10000 --output "$OUTPUT/loci"
