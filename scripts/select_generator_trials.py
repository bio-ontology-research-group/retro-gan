#!/usr/bin/env python3
"""Select completed validation-only trials, including a reusable pilot candidate."""
import argparse
import json
from pathlib import Path
from retro_gan.models.generator_data import file_sha,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,nargs='+',required=True,help='Directories containing training.json')
    p.add_argument('--required-lrs',type=float,nargs='+',default=[3e-5,1e-4])
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Selection output already exists')
    expected=None;candidates=[];seen=set()
    for root in args.runs:
        report=json.loads((root/'training.json').read_text())
        identity={k:report[k] for k in ('condition','seed','prepared_manifest')}
        identity['budget']={k:report['arguments'][k] for k in ('epochs','patience','batch_size','accumulation_steps')}
        if expected is not None and identity!=expected:raise ValueError('Candidate data, seed, condition or adaptation budgets differ')
        expected=identity
        if report.get('test_scored') is not False:raise ValueError('Trial must declare test unscored')
        for trial in report['trials']:
            if trial['stop_reason']=='pilot_step_cap':raise ValueError('Capped pilot is not a completed grid candidate')
            lr=trial['learning_rate']
            if lr in seen:raise ValueError('Duplicate learning rate; do not choose repeats using validation')
            seen.add(lr)
            adapter=root/('lr_'+format(lr,'.0e'))/'best'
            receipt=json.loads((adapter/'receipt.json').read_text())
            if receipt['prepared_manifest']!=report['prepared_manifest'] or receipt['seed']!=report['seed'] or receipt['condition']!=report['condition']:
                raise ValueError('Adapter provenance differs from trial')
            if receipt['learning_rate']!=lr or receipt['validation']['nll_per_nt']!=trial['validation_nll_per_nt']:
                raise ValueError('Adapter selection metric differs from trial')
            for name,expected_hash in receipt['files'].items():
                if file_sha(adapter/name)!=expected_hash:raise ValueError('Adapter checksum mismatch')
            candidates.append({**trial,'adapter':str(adapter.resolve()),'training_report_sha256':file_sha(root/'training.json'),
                               'adapter_receipt_sha256':file_sha(adapter/'receipt.json')})
    if set(args.required_lrs)!=seen:raise ValueError('Completed candidate learning rates differ from predeclared grid')
    selected=min(candidates,key=lambda t:(t['validation_nll_per_nt'],t['learning_rate']))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.output,{'selection_metric':'validation_nll_per_nt','test_accessed':False,
        'identity':expected,'candidates':candidates,'selected':selected})
    print(json.dumps({'selected_adapter':selected['adapter'],'learning_rate':selected['learning_rate'],
                      'validation_nll_per_nt':selected['validation_nll_per_nt']},indent=2))


if __name__=='__main__':main()
