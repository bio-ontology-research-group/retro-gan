#!/usr/bin/env python3
"""Schedule the fixed46 remaining draws; no model logic, retries or activation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

DISPATCH=Path('outputs/matched-joint-dispatch-final-v1/dispatch.json')
DISPATCH_SHA='b1e46e860ed711a69c9af652085b931c06067eeec47e32ff2c404853df1fe305'
PLAN_SHA='45cbe50a7ce1355ac27b0658041c85310af7859485f3ab7f3dbc4099e4f6a812'
REUSED={'length_a3466609b01fd31f:rfd3na_unchanged:joint:17','length_70f90a018237c35e:rfd3na_unchanged:joint:17'}
OUTPUT=Path('outputs/matched-joint-rfd3-production-v3')
RESERVATIONS=Path('outputs/matched-joint-production-reservations/rfd3-motif-zero-v3')
PYTHON=Path('outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python')


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def write(p,value):Path(p).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
def checked(value,expected=None):
    if not isinstance(value,dict) or set(value)!={'path','sha256'}:raise ValueError('Missing pinned reference')
    p=Path(value['path'])
    if not p.is_file() or p.is_symlink() or sha(p)!=value['sha256'] or (expected and value['sha256']!=expected):
        raise ValueError('Changed pinned reference: '+str(p))
    return p


def chunks_for(dispatch,registered,production_sha,addendum_sha):
    rows=[r for r in dispatch['attempts'] if r['backend']=='rfd3na']
    ids=[r['attempt']['attempt_id'] for r in rows]
    if len(ids)!=48 or len(set(ids))!=48 or not REUSED<=set(ids):raise ValueError('Fixed48 draw set changed')
    remaining=[r for r in rows if r['attempt']['attempt_id'] not in REUSED]
    if (registered.get('status')!='registered_and_ready_for_separate_GPU_review'
            or registered.get('planned_sha256')!=PLAN_SHA
            or registered.get('optimization_addendum_sha256')!=addendum_sha
            or registered.get('implementation_sha256')!=production_sha
            or set(registered.get('original_draws_registered',[]))!=REUSED
            or registered.get('native_sampling_called') is not False
            or registered.get('remaining_draws')!=46 or registered.get('draws')!=remaining):
        raise ValueError('Actual registration does not preserve fixed46 remaining draws')
    by_id={r['attempt']['attempt_id']:r for r in remaining}
    joint_ids=['length_70f90a018237c35e:rfd3na_unchanged:joint:23',
               'length_a3466609b01fd31f:rfd3na_unchanged:joint:23']
    for identifier,lengths in zip(joint_ids,[(467,225),(585,129)]):
        row=by_id.get(identifier,{}).get('attempt',{})
        if (row.get('mode'),row.get('seed'),row.get('rt_length'),row.get('rna_length'))!=('joint',23,*lengths):
            raise ValueError('Declared resource-pilot joint draw missing')
    monomers=[]
    for mode,key,length in [('protein_only','rt_length',585),('rna_only','rna_length',225)]:
        matches=[r['attempt']['attempt_id'] for r in remaining if r['attempt']['mode']==mode and r['attempt'][key]==length]
        if len(matches)!=1:raise ValueError('Unique largest monomer resource-pilot draw missing')
        monomers.extend(matches)
    pilot=joint_ids+monomers
    rest=[r['attempt']['attempt_id'] for r in remaining if r['attempt']['attempt_id'] not in pilot]
    if len(rest)!=42:raise ValueError('Resource-pilot ordering changed remaining count')
    return [pilot]+[rest[i:i+4] for i in range(0,42,4)]


def prerequisites(registered,validation,activation,bindings):
    if bindings.get('status')!='parent_reviewed_runtime_bindings':raise ValueError('Final runtime bindings remain unavailable')
    if sha(DISPATCH)!=DISPATCH_SHA:raise ValueError('Frozen dispatch changed')
    snapshot_manifest=checked(bindings['production_snapshot_manifest']);snapshot=snapshot_manifest.parent
    if snapshot_manifest.name!='SHA256SUMS':raise ValueError('Expected production snapshot manifest')
    for line in snapshot_manifest.read_text().splitlines():
        digest,name=line.split('  ',1);checked({'path':str(snapshot/name),'sha256':digest})
    wrapper=checked(bindings['production_wrapper']);addendum=checked(bindings['addendum'])
    if wrapper.resolve()!=(snapshot/'scripts/run_rfd3_motif_zero_production.py').resolve():raise ValueError('Native wrapper outside reviewed snapshot')
    add=read(addendum)
    if (add.get('runtime_variant')!='motif_empty_mask_boundary_v3' or add.get('production_authorized') is not True
            or checked(add['refs']['wrapper']).resolve()!=wrapper.resolve()
            or add['refs']['wrapper']['sha256']!=bindings['production_wrapper']['sha256']):raise ValueError('Addendum runtime identity differs')
    production_sha=bindings['production_wrapper']['sha256'];addendum_sha=bindings['addendum']['sha256']
    if Path(registered).resolve()!=(OUTPUT/'remaining_draws.json').resolve():raise ValueError('Unexpected registration mapping')
    cpu=read(validation)
    expected={'status':'actual_cpu_validation_passed','fixed_draws':48,'registered_reuse_draws':2,
        'remaining_eligible_draws':46,'native_sampling_called':False,'registrations_created':False,
        'production_activated':False,'implementation_sha256':production_sha,'addendum_sha256':addendum_sha,
        'native_capacity_output_parsed':True,'all48_native_input_receipts_and_files_verified':True}
    if any(cpu.get(k)!=v for k,v in expected.items()):raise ValueError('Actual CPU validation prerequisite failed')
    parent=read(activation)
    if (parent.get('status')!='parent_approved_production' or parent.get('wrapper_sha256')!=production_sha
            or parent.get('addendum_sha256')!=addendum_sha):raise ValueError('Separate production activation missing')
    return chunks_for(read(DISPATCH),read(registered),production_sha,addendum_sha)


def build(a):
    bindings=read(a.runtime_bindings)
    chunks=prerequisites(a.registered,a.cpu_validation,a.parent_activation,bindings)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    write(out/'chunks.json',{'status':'actual_prerequisites_bound_pending_GPU_launch_review',
        'schema_version':'retro_gan.rfd3_remaining_chunks.v3','registered':ref(a.registered),
        'cpu_validation':ref(a.cpu_validation),'parent_activation':ref(a.parent_activation),
        'dispatch':ref(DISPATCH),'runtime_bindings':ref(a.runtime_bindings),
        'implementation':ref(__file__),'launcher':ref(Path(__file__).with_name('ibex_matched_rfd3_array.sbatch')),
        'chunks':chunks,'remaining_draws':46,'original_draws_reused':2,'concurrency':1,'max_draws_per_chunk':4,
        'initial_software_resource_pilot_chunk':0,'later_chunks_require_separate_parent_review':True,
        'result_root':str((out/'results').resolve()),'GPU_submission_authorized':False,
        'scope':'Fixed native draws only; all failures retained. Build does not activate or submit.'})


def run_one(identifier,row,activation,out,bindings):
    key=row['output_key'];destination=OUTPUT/key;reservation=RESERVATIONS/(key+'.json')
    snapshot=Path(bindings['production_snapshot_manifest']['path']).parent
    wrapper=Path(bindings['production_wrapper']['path']);production_sha=bindings['production_wrapper']['sha256']
    addendum=Path(bindings['addendum']['path']);addendum_sha=bindings['addendum']['sha256']
    command=[str(PYTHON.resolve()),str(wrapper.resolve()),
        'run','--addendum',str(addendum.resolve()),'--addendum-sha256',addendum_sha,
        '--parent-activation',str(activation.resolve()),'--attempt-id',identifier,'--threads','8']
    result={'attempt_id':identifier,'output':str(destination),'command':command,'subprocess_called':False,'valid':False}
    if destination.exists() or reservation.exists():
        result['status']='existing_reservation_preserved_no_retry'
    else:
        env=dict(os.environ);env.update(PYTHONPATH=str((snapshot/'src').resolve()),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
        try:
            with (out/(key+'.log')).open('x') as log:
                result['subprocess_called']=True
                p=subprocess.run(['/usr/bin/time','-v','-o',str(out/(key+'.resources.txt'))]+command,
                                 stdout=log,stderr=subprocess.STDOUT,env=env)
            result.update(returncode=p.returncode,status='native_wrapper_returned' if p.returncode==0 else 'native_wrapper_failed')
        except Exception as exc:result.update(status='dispatch_exception',error=repr(exc))
    if reservation.exists():
        saved=read(reservation)
        if saved.get('attempt_id')!=identifier or saved.get('optimization_addendum_sha256')!=addendum_sha:
            raise ValueError('Existing reservation belongs to another draw/addendum')
        result['reservation']=ref(reservation)
    execution=destination/'execution.json';record=destination/'attempt.json'
    if execution.exists():
        e=read(execution)
        if (e.get('planned_attempt_id')!=identifier or e.get('implementation_sha256')!=production_sha
                or e.get('optimization_addendum_sha256')!=addendum_sha):raise ValueError('Execution identity mismatch')
        result.update(execution=ref(execution),recorded_status=e['status'])
        if e['status']=='started':result['status']='attempt_incomplete_no_liveness_claim'
    if record.exists():
        value=read(record)
        if value.get('attempt_id')!=identifier or value.get('planned_attempts_sha256')!=PLAN_SHA:raise ValueError('Output record identity mismatch')
        result['attempt_record']=ref(record)
        result['valid']=bool(value.get('valid') and execution.exists() and read(execution).get('exit_code')==0)
    return result


def run(a):
    mapping=read(checked({'path':str(a.mapping),'sha256':a.mapping_sha256}))
    if checked(mapping['implementation']).resolve()!=Path(__file__).resolve():raise ValueError('Chunk implementation changed')
    checked(mapping['launcher']);checked(mapping['dispatch'],DISPATCH_SHA)
    bindings=read(checked(mapping['runtime_bindings']))
    registered=checked(mapping['registered']);validation=checked(mapping['cpu_validation']);activation=checked(mapping['parent_activation'])
    expected=prerequisites(registered,validation,activation,bindings)
    if (mapping['chunks']!=expected or mapping['remaining_draws']!=46 or mapping['concurrency']!=1
            or mapping['max_draws_per_chunk']!=4 or mapping['original_draws_reused']!=2):raise ValueError('Chunk allocation differs')
    if not 0<=a.chunk_index<12:raise ValueError('Chunk outside fixed12')
    require_chunk_release(mapping,a.mapping_sha256,a.chunk_index,a.pilot_review,a.pilot_review_sha256)
    if os.environ.get('PYTHONHASHSEED')!='17' or os.environ.get('RFD3_LOW_MEMORY_MODE')!='0':raise ValueError('Frozen process settings required')
    rows={r['attempt']['attempt_id']:r for r in read(DISPATCH)['attempts']}
    out=Path(mapping['result_root'])/str(a.chunk_index);out.mkdir(parents=True,exist_ok=False)
    summary={'status':'incomplete','mapping_sha256':a.mapping_sha256,'chunk_index':a.chunk_index,
        'planned_attempt_ids':expected[a.chunk_index],'results':[],'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
    write(out/'summary.json',summary)
    for identifier in summary['planned_attempt_ids']:
        try:result=run_one(identifier,rows[identifier],activation,out,bindings)
        except Exception as exc:result={'attempt_id':identifier,'status':'audit_or_dispatch_exception_retained','error':repr(exc),'valid':False}
        summary['results'].append(result);write(out/'summary.json',summary)
    summary.update(status='all_planned_attempts_accounted_for',valid_draws=sum(r['valid'] for r in summary['results']))
    write(out/'summary.json',summary)


def require_chunk_release(mapping,mapping_sha,index,review_path,review_sha):
    """A later batch needs a separate software/resource review, never quality selection."""
    if index==0:return
    if review_path is None or review_sha is None:raise ValueError('Only initial chunk0 released; pilot review required')
    review=read(checked({'path':str(review_path),'sha256':review_sha}))
    if (review.get('status')!='parent_approved_remaining_chunks' or review.get('mapping_sha256')!=mapping_sha
            or review.get('software_and_resource_audit_passed') is not True
            or review.get('quality_or_profile_selection') is not False):raise ValueError('Later-chunk review does not bind software/resource gate')
    pilot_path=checked(review['pilot_summary'])
    if pilot_path.resolve()!=(Path(mapping['result_root'])/'0/summary.json').resolve():raise ValueError('Wrong pilot summary path')
    pilot=read(pilot_path)
    if (pilot.get('status')!='all_planned_attempts_accounted_for' or pilot.get('mapping_sha256')!=mapping_sha
            or pilot.get('planned_attempt_ids')!=mapping['chunks'][0] or len(pilot.get('results',[]))!=4):
        raise ValueError('Pilot attempts incomplete or identity differs')


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='phase',required=True)
    p=sub.add_parser('build');p.set_defaults(func=build)
    for name in ['registered','cpu-validation','parent-activation','runtime-bindings','output']:p.add_argument('--'+name,type=Path,required=True)
    p=sub.add_parser('run');p.set_defaults(func=run);p.add_argument('--mapping',type=Path,required=True)
    p.add_argument('--mapping-sha256',required=True);p.add_argument('--chunk-index',type=int,required=True)
    p.add_argument('--pilot-review',type=Path);p.add_argument('--pilot-review-sha256')
    args=parser.parse_args();args.func(args)


if __name__=='__main__':main()
