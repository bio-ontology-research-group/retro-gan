#!/usr/bin/env python3
"""Execute genuine predeclared adaptation trials in one process; never score test."""
import argparse
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from retro_gan.models.generator import train
from retro_gan.models.generator_data import file_sha,fresh_directory,load_prepared,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=8)
    args=p.parse_args();plan=json.loads(args.plan.read_text())
    _,manifest=load_prepared(args.prepared)
    if manifest['tokens_sha256']!=plan['expected_prepared_tokens_sha256']:
        raise ValueError('Plan targets different prepared data')
    if args.threads<1:raise ValueError('Positive thread count required')
    torch.set_num_threads(args.threads)
    out=fresh_directory(args.output);reports=[]
    receipt={'plan_sha256':file_sha(args.plan),'plan':plan,'prepared_manifest':manifest,
        'software':{k:importlib.metadata.version(k) for k in ('torch','transformers','peft','tokenizers','safetensors','accelerate')},
        'source_sha256':{k:file_sha(k) for k in ('src/retro_gan/models/generator.py','src/retro_gan/models/generator_data.py','scripts/run_generator_grid.py')},
        'test_scored':False,'runs':reports}
    for trial in plan['runs']:
        if Path(trial['name']).name!=trial['name']:raise ValueError('Unsafe trial name')
        if trial['condition'] not in ('protein','null','family','shuffled'):raise ValueError('Unknown condition')
        if any(lr<=0 for lr in trial['learning_rates']):raise ValueError('Nonpositive learning rate')
        report=train(SimpleNamespace(stage='train',prepared=args.prepared,checkpoint=args.checkpoint,
            output=out/trial['name'],device=args.device,threads=args.threads,condition=trial['condition'],
            learning_rates=trial['learning_rates'],seed=plan['seed'],epochs=plan['epochs'],patience=plan['patience'],
            batch_size=plan['batch_size'],accumulation_steps=plan['accumulation_steps'],max_steps=None,
            plan_sha256=file_sha(args.plan)))
        reports.append({'name':trial['name'],'report_path':str(out/trial['name']/'training.json'),
                        'report_sha256':file_sha(out/trial['name']/'training.json'),'selected':report['selected']})
        write_json(out/'grid_receipt.json',receipt)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
