#!/usr/bin/env python3
"""Pre-split CPU audit of common frozen-encoder and generator sequence coverage."""
import argparse
from collections import Counter
from pathlib import Path
import json
from retro_gan.models.generator import tokenizers
from retro_gan.models.generator_data import (RNA_ENCODING,decode_rna,file_sha,fresh_directory,
    read_jsonl,verify_checkpoint,write_json)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    verify_checkpoint(args.checkpoint);pt,rt=tokenizers(args.checkpoint)
    rows=read_jsonl(args.pairs);accepted=[];rejected=[];lengths=[]
    for row in rows:
        protein,rna=row.get('rt_sequence',''),row.get('rna_sequence','');reasons=[]
        if not protein or set(protein)-set('ACDEFGHIKLMNPQRSTVWY'):reasons.append('unsupported_protein_alphabet')
        if not rna or set(rna)-set('ACGU'):reasons.append('unsupported_RNA_alphabet')
        if len(protein)>1022:reasons.append('frozen_protein_encoder_length')
        if len(rna)>1022:reasons.append('frozen_RNA_encoder_length')
        if not reasons:
            pi=pt(protein,truncation=False)['input_ids'];ri=rt(rna.translate(RNA_ENCODING),truncation=False)['input_ids']
            if len(pi)>1024:reasons.append('generator_protein_token_length')
            if len(ri)>512:reasons.append('generator_RNA_token_length')
            if pt.unk_token_id in pi or pt.decode(pi,skip_special_tokens=True).replace(' ','').upper()!=protein:
                reasons.append('protein_tokenizer_round_trip')
            if rt.unk_token_id in ri or decode_rna(rt.decode(ri,skip_special_tokens=True))!=rna:
                reasons.append('RNA_tokenizer_round_trip')
            lengths.append({'pair_id':row['pair_id'],'protein_aa':len(protein),'RNA_nt':len(rna),
                            'protein_tokens':len(pi),'RNA_tokens':len(ri)})
        if reasons:rejected.append({'pair_id':row['pair_id'],'reasons':reasons})
        else:accepted.append(row)
    out=fresh_directory(args.output)
    for name,records in [('eligible_pairs',accepted),('rejected_pairs',rejected),('token_lengths',lengths)]:
        (out/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in records))
    report={'input_sha256':file_sha(args.pairs),'checkpoint_provenance_sha256':file_sha(args.checkpoint/'provenance.json'),
        'n_input':len(rows),'n_eligible':len(accepted),'n_rejected':len(rejected),
        'exclusion_counts':dict(Counter(reason for row in rejected for reason in row['reasons'])),
        'limits':{'RT_residues':1022,'RNA_nucleotides':1022,'protein_tokens':1024,'RNA_tokens':512},
        'eligible_sha256':file_sha(out/'eligible_pairs.jsonl'),'partition_selected':False,'truncation_performed':False}
    write_json(out/'coverage.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
