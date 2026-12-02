#!/usr/bin/env python3
"""Score a held-out candidate table using saved association-head weights."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from retro_gan.models.association_head import make_head
from retro_gan.models.baseline import load_embedding_features, table
from retro_gan.models.generator_data import file_sha, fresh_directory, read_jsonl, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-run',type=Path,required=True)
    p.add_argument('--pairs',type=Path,required=True)
    p.add_argument('--embeddings',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args();torch.set_num_threads(args.threads)
    report=json.loads((args.model_run/'metrics.json').read_text())
    if file_sha(args.model_run/'head.pt')!=report['weights_sha256'] or file_sha(args.model_run/'normalization.npz')!=report['normalization_sha256']:
        raise ValueError('Saved model integrity failure')
    rows=read_jsonl(args.pairs);tab=table(rows)
    x,y=[load_embedding_features(args.embeddings,tab[i],kind).astype(np.float32) for i,kind in enumerate(('rt','rna'))]
    model=make_head(report['protein_dim'],report['rna_dim'])
    model.load_state_dict(torch.load(args.model_run/'head.pt',map_location='cpu',weights_only=True));model.eval()
    with np.load(args.model_run/'normalization.npz',allow_pickle=False) as norms:
        x=(x-norms['protein_center'])/norms['protein_scale'];y=(y-norms['rna_center'])/norms['rna_scale']
    with torch.inference_mode():scores=model(torch.from_numpy(x),torch.from_numpy(y)).numpy()
    out=fresh_directory(args.output)
    np.savez_compressed(out/'association_scores.npz',scores=scores,rt_sequences=np.asarray(tab[0]),rna_sequences=np.asarray(tab[1]))
    write_json(out/'receipt.json',{'task':'association_ranking_not_binding_probability','model_weights_sha256':report['weights_sha256'],
        'pairs_sha256':file_sha(args.pairs),'embeddings_sha256':file_sha(args.embeddings),'shape':list(scores.shape)})


if __name__=='__main__':main()
