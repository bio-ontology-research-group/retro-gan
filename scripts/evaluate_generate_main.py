#!/usr/bin/env python3
"""Execute a finite, reviewed held-out phase using immutable validation winners."""
import argparse
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace
import time
import torch
from retro_gan.models.generator import evaluate,generate
from retro_gan.models.generator_data import file_sha,load_prepared,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['evaluate','generate'],required=True)
    p.add_argument('--variants',nargs='+',choices=['pretrained','protein','null','family','protein-shuffled'],required=True)
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--selections',type=Path,required=True)
    for condition in ['protein','null','family']:p.add_argument('--'+condition+'-adapter',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--threads',type=int,default=8)
    args=p.parse_args()
    if args.threads<1 or args.batch_size<1:raise ValueError('Positive batch/thread count required')
    if len(args.variants)!=len(set(args.variants)):raise ValueError('Repeated variants would duplicate work')
    if args.phase=='evaluate' and 'protein-shuffled' in args.variants:raise ValueError('Protein swaps are already included in native protein evaluation')
    torch.set_num_threads(args.threads)
    _,manifest=load_prepared(args.prepared)
    adapters={condition:getattr(args,condition+'_adapter') for condition in ['protein','null','family']}
    selections={}
    for condition,adapter in adapters.items():
        path=args.selections/(condition+'.json');selection=json.loads(path.read_text())
        if selection['test_accessed'] is not False or selection['selection_metric']!='validation_nll_per_nt':
            raise ValueError('Only validation-selected adapters permitted')
        if selection['identity']['prepared_manifest']!=manifest or selection['identity']['condition']!=condition or selection['identity']['seed']!=17:
            raise ValueError('Selection does not match primary seed17 task/data')
        if file_sha(adapter/'receipt.json')!=selection['selected']['adapter_receipt_sha256']:
            raise ValueError('Relocated adapter differs from selected winner')
        selections[condition]={'selection_sha256':file_sha(path),'adapter_receipt_sha256':file_sha(adapter/'receipt.json')}
    runtime={'software':{k:importlib.metadata.version(k) for k in ['torch','transformers','peft','tokenizers','safetensors']},
        'device':args.device,'precision':'bfloat16_autocast' if args.device=='cuda' else 'float32',
        'source_sha256':{name:file_sha(name) for name in ['scripts/evaluate_generate_main.py','src/retro_gan/models/generator.py']}}
    if args.device=='cuda':
        if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():raise ValueError('Exactly one BF16-capable allocated GPU required')
        props=torch.cuda.get_device_properties(0)
        runtime.update(gpu_name=props.name,gpu_total_bytes=props.total_memory)
        required_bytes = 80_000_000_000 if args.phase == 'generate' and args.batch_size >= 64 else 40_000_000_000
        if props.total_memory<required_bytes:
            raise ValueError('Reviewed phase/batch requires at least '+str(required_bytes//1_000_000_000)+'GB physical GPU memory')
    print(json.dumps({'phase':args.phase,'variants':args.variants,'runtime':runtime}),flush=True)
    for variant in args.variants:
        condition='protein' if variant=='pretrained' else 'shuffled' if variant=='protein-shuffled' else variant
        adapter=None if variant=='pretrained' else adapters['protein' if variant=='protein-shuffled' else variant]
        name='pretrained' if variant=='pretrained' else variant+'-seed17'
        output=args.output/('likelihood' if args.phase=='evaluate' else 'generation')/name
        if output.exists():raise ValueError('Phase output already exists; choose only unfinished variants')
        if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
        started=time.monotonic()
        options=SimpleNamespace(prepared=args.prepared,checkpoint=args.checkpoint,adapter=adapter,
            output=output,device=args.device,batch_size=args.batch_size,threads=args.threads,condition=condition,
            split='test',seed=17,ranking=True,candidates=16,max_new_tokens=512)
        result=(evaluate if args.phase=='evaluate' else generate)(options)
        receipt={'variant':variant,'phase':args.phase,'elapsed_seconds':time.monotonic()-started,
            'runtime':runtime,'selections':selections,'prepared_manifest':manifest,
            'metrics_sha256':file_sha(output/'metrics.json'),'batch_size':args.batch_size}
        if args.device=='cuda':
            receipt.update(peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
            torch.cuda.empty_cache()
        write_json(output/'execution.json',receipt)
        print(json.dumps({'completed':str(output),'elapsed_seconds':receipt['elapsed_seconds']}),flush=True)


if __name__=='__main__':main()
