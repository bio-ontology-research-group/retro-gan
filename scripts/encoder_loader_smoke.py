#!/usr/bin/env python3
"""CPU-only official encoder load and one real sequence per modality."""
import json
from pathlib import Path
import torch
from retro_gan.models.baseline import load_pairs
from retro_gan.models.embeddings import extract

root = Path(__file__).resolve().parents[1]
rows, _ = load_pairs(root/'data/processed/natural_pairs.jsonl', allow_partial=True)
torch.set_num_threads(4)
reports = {}
for kind, filename in [('rt', 'esm2_t30_150M_UR50D.pt'), ('rna', 'RNA-FM_pretrained.pth')]:
    # Real shortest input is enough to check loading, alphabet and pooling.
    sequence = min({r[kind+'_sequence'] for r in rows}, key=len)
    vectors, report = extract([sequence], root/'checkpoints'/filename, kind, 'cpu', 2048, 'float32', 0)
    assert vectors.shape[0] == 1
    reports[kind] = report
out = root/'outputs/encoder-loader-smoke.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(reports, indent=2)+'\n')
print(out, flush=True)
