#!/bin/bash
set -euo pipefail
CODE_ROOT=$1
LOCI=$2
MODELS=$3
OUTPUT=$4
PROFILE=$5
CPUS=$6
CM_Z_MB=${7:-10}
PYTHON=/project/k10018/sw/envs/pyhmmer/bin/python
"$PYTHON" -u "$CODE_ROOT/scripts/hpc/annotate_retron_rna.py" \
  --loci "$LOCI" --models "$MODELS" --output "$OUTPUT/rna" \
  --cmsearch /project/k10018/sw/envs/rakpr/annotation/bin/cmsearch \
  --cpus "$CPUS" --z-mb "$CM_Z_MB" --filter-z-mb 500
"$PYTHON" -u "$CODE_ROOT/scripts/hpc/scan_retron_rt.py" \
  --fasta "$OUTPUT/rna/rt_locus_proteins.faa" --hmm "$PROFILE" \
  --output "$OUTPUT/exact_rt" --cpus "$CPUS" --database-size 1767314
