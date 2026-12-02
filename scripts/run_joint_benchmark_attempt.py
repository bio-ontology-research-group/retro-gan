#!/usr/bin/env python
"""Execute one predeclared native joint/monomer draw, preserving failures in its index row."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from retro_gan.models.joint_diffusion import file_sha,fresh,write_json
from retro_gan.models.joint_benchmark import build_plan,empty_record,generator_backend,audit_sequence_lengths


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['planned','prepared','source','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--attempt-id',required=True)
    for name in ['bundle','checkpoint','checkpoint-receipt','preflight-receipt','selection','training-prepared','training-receipt','adapter']:
        p.add_argument('--'+name,type=Path)
    args=p.parse_args();plan=json.loads(args.planned.read_text());rebuilt=build_plan(plan['protocol'])
    if any(plan[key]!=rebuilt[key] for key in ['attempts','monomer_attempts']):raise ValueError('Frozen plan differs from deterministic cases')
    matches=[r for r in plan['attempts']+plan['monomer_attempts'] if r['design_id']==args.attempt_id]
    if len(matches)!=1:raise ValueError('Unknown/duplicate attempt identifier')
    row=matches[0]
    if row.get('stage')=='protein_redesign':raise ValueError('Downstream protein redesign must use the separately audited cascade wrapper')
    if row['mode'] not in ['joint','protein_only','rna_only']:raise ValueError('Derived controls are assembled, never sampled')
    backend=generator_backend(row['generator'])
    if plan['protocol']['status']!='frozen_after_full_size_resource_gate':
        raise ValueError('Benchmark execution requires parent-frozen full-size resource/runtime protocol')
    out=fresh(args.output);record=empty_record(row,'native_attempt_not_completed')
    record['planned_attempts_sha256']=file_sha(args.planned)
    write_json(out/'attempt.json',record)
    common=dict(source=args.source,prepared=args.prepared,output=out/'run',seed=row['seed'],samples=1,mode=row['mode'])
    expected={'protein':row['rt_length'],'rna':row['rna_length']}
    if row['mode']!='joint':expected={row['mode'].removesuffix('_only'):expected[row['mode'].removesuffix('_only')]}
    try:
        if backend=='rfd3na':
            from retro_gan.models.joint_diffusion import run
            case=json.loads((args.prepared/'case.json').read_text())
            if case['expected_polymers']!=expected:raise ValueError('Prepared native lengths differ from planned attempt')
            if not all([args.checkpoint,args.checkpoint_receipt,args.preflight_receipt]):raise ValueError('RFD3 provenance arguments missing')
            run(SimpleNamespace(**common,checkpoint=args.checkpoint,checkpoint_receipt=args.checkpoint_receipt,
                preflight_receipt=args.preflight_receipt,steps=plan['protocol']['rfd3na_sampling']['steps']))
        elif backend=='rfd4':
            from retro_gan.models.joint_rfd4_run import run
            receipt=json.loads((args.prepared/'receipt.json').read_text())
            if receipt['expected_polymers']!=expected:raise ValueError('Prepared native lengths differ from planned attempt')
            adapted=row['generator']=='rfd4_retron_validation_selected'
            if adapted!=bool(args.selection):raise ValueError('Unchanged/adapted selection binding mismatch')
            if not args.bundle:raise ValueError('Pinned RFD4 bundle required')
            run(SimpleNamespace(**common,bundle=args.bundle,selection=args.selection,training_prepared=args.training_prepared,
                training_receipt=args.training_receipt,adapter=args.adapter))
    except Exception as error:
        record['failure_reasons']=['native_execution_or_validation_failure']
        record['error']=f'{type(error).__name__}: {error}'
    execution=out/'run/execution.json';verification=out/'run/design_verification.json'
    if execution.exists():
        record['execution_receipt_sha256']=file_sha(execution);record['execution_receipt_path']=str(execution.resolve())
    if verification.exists():
        verified=json.loads(verification.read_text());designs=verified.get('designs',[])
        if len(designs)==1:
            design=designs[0]
            for chain in design.get('chains',[]):
                polymer=chain['polymer']
                if polymer not in expected:continue
                prefix='rt' if polymer=='protein' else 'rna'
                record[prefix+'_sequence']=chain['sequence'];record[prefix+'_sha256']=chain['sequence_sha256']
                record[polymer+'_chain']=chain['chain'];record[polymer+'_residue_offset']=chain['residue_offset']
            record['structure_path']=str((out/'run'/design['file']).resolve());record['structure_sha256']=design['sha256']
            if verified['all_expected_outputs_valid'] and 'error' not in record:
                record['valid']=True;record['failure_reasons']=[]
            else:record['failure_reasons']=sorted(set(record['failure_reasons']+design.get('issues',[])))
    audit_sequence_lengths(record)
    write_json(out/'attempt.json',record)
    (out/'output_records.jsonl').write_text(json.dumps(record,sort_keys=True)+'\n')
    print(json.dumps({'design_id':record['design_id'],'valid':record['valid'],'failure_reasons':record['failure_reasons']}),flush=True)

if __name__=='__main__':main()
