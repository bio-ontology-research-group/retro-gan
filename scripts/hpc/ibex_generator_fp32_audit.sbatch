#!/bin/bash
#SBATCH --job-name=retro-fp32-audit
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/generator-fp32-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
PYTHON=/ibex/scratch/projects/c2014/rob/miniconda3/envs/esmfold_hf/bin/python
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/generator-deps"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$ROOT/work/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR" "outputs/generator-fp32-$SLURM_JOB_ID"
RUN="outputs/generator-fp32-$SLURM_JOB_ID"
sha256sum scripts/hpc/ibex_generator_fp32_audit.sbatch scripts/rna_generator.py \
  src/retro_gan/models/generator.py src/retro_gan/models/generator_data.py \
  data/benchmark/full5518_tokenized_v1/manifest.json \
  outputs/generator-pilot-432059/train/lr_1e-04/best/receipt.json > "$RUN/source-sha256.txt"
"$PYTHON" - "$RUN" <<'PY'
import hashlib, importlib.metadata, json, os, platform, sys
from pathlib import Path
import torch
assert torch.__version__ == '2.5.1+cu121', 'Match primary inference Torch version'
p = Path('outputs/generator-pilot-432059/train/lr_1e-04/best/receipt.json')
assert hashlib.sha256(p.read_bytes()).hexdigest() == 'e6fff09d37e80b392bf9da97d526c25d13d97fb4aa9c4728b594b9aaf5fd541a'
receipt = {'task': 'numerical_precision_sensitivity_not_model_selection',
    'slurm_job_id': os.environ['SLURM_JOB_ID'], 'hostname': platform.node(),
    'device': 'cpu', 'precision': 'float32', 'batch_size': 64, 'threads': 8,
    'ranking': False, 'test_native_pairs': 212, 'test_swapped_pairs': 208,
    'software': {k: importlib.metadata.version(k) for k in ['torch','transformers','peft','tokenizers','safetensors']}}
(Path(sys.argv[1])/'runtime.json').write_text(json.dumps(receipt, indent=2)+'\n')
PY
/usr/bin/time -v "$PYTHON" scripts/rna_generator.py evaluate \
  --prepared data/benchmark/full5518_tokenized_v1 \
  --checkpoint checkpoints/rnatranslator \
  --adapter outputs/generator-pilot-432059/train/lr_1e-04/best \
  --output "$RUN/likelihood" --condition protein --split test --seed 17 \
  --device cpu --batch-size 64 --threads 8
