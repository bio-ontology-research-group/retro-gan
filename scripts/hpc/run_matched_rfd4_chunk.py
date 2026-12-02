#!/usr/bin/env python3
"""Run the 47 remaining fixed RFD4 draws in bounded chunks, without retries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ref(path):return {'path':str(Path(path).resolve()),'sha256':sha(path)}
def check(value):
    path=Path(value['path'])
    if not path.is_file() or sha(path)!=value['sha256']:raise ValueError('Pinned artifact changed: '+str(path))
    return path
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def chunks_for(dispatch,policy):
    """Preserve plan order and remove only the explicitly registered original draw."""
    pilot=policy['backends']['rfd4']['reused_pilot']['attempt_id']
    rows=[r for r in dispatch['attempts'] if r['backend']=='rfd4']
    if len(rows)!=48 or len({r['attempt']['attempt_id'] for r in rows})!=48:
        raise ValueError('Expected exactly48 distinct unchanged RFD4 draws')
    original=[r for r in rows if r['attempt']['attempt_id']==pilot]
    if len(original)!=1 or original[0]['attempt']['mode']!='joint' or original[0]['attempt']['seed']!=17:
        raise ValueError('Registered original seed17 joint pilot missing')
    if (original[0]['attempt']['rt_length'],original[0]['attempt']['rna_length'])!=(585,129):
        raise ValueError('Registered pilot is not the largest original draw')
    if any(r['attempt']['generator']!='rfd4_unchanged' for r in rows):
        raise ValueError('Only unchanged RFD4 may enter this array')
    ids=[r['attempt']['attempt_id'] for r in rows if r['attempt']['attempt_id']!=pilot]
    return [ids[start:start+4] for start in range(0,len(ids),4)]


def build(args):
    dispatch=read(args.dispatch);policy=read(args.runtime_policy)
    if policy['dispatch_sha256']!=sha(args.dispatch):raise ValueError('Runtime policy/dispatch mismatch')
    chunks=chunks_for(dispatch,policy)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    write(output/'chunks.json',{'schema_version':'retro_gan.rfd4_chunks.v1',
        'dispatch':ref(args.dispatch),'runtime_policy':ref(args.runtime_policy),
        'implementation':ref(__file__),'launcher':ref(Path(__file__).with_name('ibex_matched_rfd4_array.sbatch')),
        'chunks':chunks,'new_draws':47,'reused_original_draws':1,
        'max_draws_per_chunk':4,'concurrency':1,'full_paired_rows':200,'full_monomer_component_rows':56,
        'result_root':str((output/'results').resolve()),
        'scope':'Unchanged RFD4 only; other planned methods remain explicit, without a completion claim.'})


def run_one(attempt_id,row,dispatch_path,policy_path,policy,dispatcher,output):
    """Any durable reservation is preserved; interrupted or invalid draws are never retried."""
    destination=Path(policy['output_root'])/row['output_key']
    command=[policy['backends']['rfd4']['python'],str(dispatcher),'run','--dispatch',str(dispatch_path),
             '--runtime-policy',str(policy_path),'--attempt-id',attempt_id]
    result={'attempt_id':attempt_id,'command':command,'subprocess_called':False,'output':str(destination)}
    if destination.exists():
        result['status']='existing_reservation_preserved_no_retry'
    else:
        result['subprocess_called']=True
        try:
            with (output/(row['output_key']+'.log')).open('x') as log:
                process=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            result['returncode']=process.returncode
            result['status']='dispatcher_returned' if process.returncode==0 else 'dispatcher_failed'
        except Exception as exc:result.update(status='dispatch_exception',error=repr(exc))
    receipt=destination/'dispatch_execution.json'
    if receipt.exists():
        value=read(receipt)
        if (value['attempt_id']!=attempt_id or value['dispatch_sha256']!=sha(dispatch_path)
                or value['runtime_policy_sha256']!=sha(policy_path)):
            raise ValueError('Preserved attempt belongs to another dispatch/policy')
        result['dispatch_receipt']=ref(receipt);result['recorded_status']=value['status']
        if value['status']=='started':result['status']='attempt_incomplete_no_liveness_claim'
    record=destination/'attempt.json'
    if record.exists():result.update(attempt_record=ref(record),valid=read(record)['valid'])
    else:result['valid']=False
    return result


def run(args):
    if sha(args.mapping)!=args.mapping_sha256:raise ValueError('Chunk mapping hash mismatch')
    mapping=read(args.mapping)
    if check(mapping['implementation']).resolve()!=Path(__file__).resolve():raise ValueError('Chunk runner source differs')
    check(mapping['launcher'])
    dispatch_path=check(mapping['dispatch']);policy_path=check(mapping['runtime_policy'])
    dispatch=read(dispatch_path);policy=read(policy_path)
    if policy['dispatch_sha256']!=sha(dispatch_path) or mapping['chunks']!=chunks_for(dispatch,policy):
        raise ValueError('Frozen chunk mapping differs from fixed planned draws')
    if not 0<=args.chunk_index<len(mapping['chunks']):raise ValueError('Chunk index outside declared array')
    backend=policy['backends']['rfd4'];snapshot=Path(backend['source_snapshot']).resolve()
    if (os.environ.get('PYTHONPATH')!=str(snapshot/'src') or os.environ.get('PYTHONNOUSERSITE')!='1'):
        raise ValueError('Only immutable snapshot source may be imported')
    for path,digest in backend['pinned_files'].items():
        if sha(path)!=digest:raise ValueError('Runtime snapshot changed: '+path)
    dispatcher=check(dispatch['implementation'])
    rows={r['attempt']['attempt_id']:r for r in dispatch['attempts']}
    pilot=rows[backend['reused_pilot']['attempt_id']]
    registration=Path(policy['output_root'])/pilot['output_key']/'dispatch_execution.json'
    registered=read(registration)
    if (registered.get('status')!='completed' or registered.get('reused_pilot') is not True
            or registered.get('native_sampling_called') is not False
            or registered.get('dispatch_sha256')!=sha(dispatch_path)
            or registered.get('runtime_policy_sha256')!=sha(policy_path)):
        raise ValueError('Original pilot must be registered without sampling before the array')
    out=Path(mapping['result_root'])/str(args.chunk_index);out.mkdir(parents=True,exist_ok=False)
    summary={'mapping_sha256':args.mapping_sha256,'chunk_index':args.chunk_index,
             'planned_attempt_ids':mapping['chunks'][args.chunk_index], 'results':[],
             'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'status':'incomplete'}
    write(out/'summary.json',summary)
    for attempt_id in summary['planned_attempt_ids']:
        summary['results'].append(run_one(attempt_id,rows[attempt_id],dispatch_path,policy_path,policy,dispatcher,out))
        write(out/'summary.json',summary)
    summary['status']='all_planned_attempts_accounted_for'
    summary['valid_draws']=sum(r['valid'] for r in summary['results'])
    write(out/'summary.json',summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('build')
    for name in ('dispatch','runtime-policy','output'):p.add_argument('--'+name,type=Path,required=True)
    p.set_defaults(func=build)
    p=sub.add_parser('run');p.add_argument('--mapping',type=Path,required=True)
    p.add_argument('--mapping-sha256',required=True);p.add_argument('--chunk-index',type=int,required=True)
    p.set_defaults(func=run)
    args=parser.parse_args();args.func(args)


if __name__=='__main__':main()
