#!/usr/bin/env python3
"""Map audited inputs and dispatch each unchanged joint/monomer draw at most once."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess

from retro_gan.models.joint_benchmark import build_plan, empty_record, digest, audit_sequence_lengths, require_backend_resource, COMMON_FROZEN_STATUS
from retro_gan.models.joint_diffusion import file_sha, fresh, write_json

ALLOWED={'rfd3na_unchanged':'rfd3na','rfd4_unchanged':'rfd4'}
MODES={'joint','protein_only','rna_only'}
INPUT_PLAN_SHA='dd533f9e6c28feafe6634c80390563cfd054bd43931e0be55b181927022825b7'
RUNNER=Path(__file__).with_name('run_joint_benchmark_attempt.py')
INPUT_VALIDATOR=Path(__file__).parent/'hpc/prepare_matched_joint_inputs.py'
NATIVE_IMPLEMENTATIONS={name:Path(__file__).parents[1]/'src/retro_gan/models'/file
    for name,file in [('rfd3na','joint_diffusion.py'),('rfd4','joint_rfd4_run.py')]}


def read(path):return json.loads(Path(path).read_text())
def reference(path):return {'path':str(path),'sha256':file_sha(path)}
def checked(ref):
    path=Path(ref['path'])
    if path.is_symlink() or not path.is_file() or file_sha(path)!=ref['sha256']:raise ValueError('Pinned artifact changed: '+str(path))
    return path


def input_validator():
    spec=importlib.util.spec_from_file_location('matched_input_validation',INPUT_VALIDATOR)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.validate_receipt


def expected_lengths(row):
    expected={'protein':row['rt_length'],'rna':row['rna_length']}
    return expected if row['mode']=='joint' else {row['mode'].removesuffix('_only'):expected[row['mode'].removesuffix('_only')]}


def map_inputs(protocol, input_plan):
    """Every deterministic draw gets exactly its length/class/mode-matched CPU input."""
    rebuilt=build_plan(protocol)
    tasks={r['id']:r for r in input_plan['tasks']}
    cases={r['case_id']:r for r in input_plan['cases']}
    if len(tasks)!=46 or len(cases)!=8:raise ValueError('Reviewed46-input/eight-case mapping changed')
    rows=[]
    for row in rebuilt['attempts']+rebuilt['monomer_attempts']:
        if row['generator'] not in ALLOWED or row['mode'] not in MODES:continue
        backend=ALLOWED[row['generator']]
        task=tasks[cases[row['case_id']]['inputs'][backend+'/'+row['mode']]]
        expected=expected_lengths(row)
        if task['model']!=backend or task['mode']!=row['mode'] or {k:v for k,v in task['lengths'].items() if v}!=expected:
            raise ValueError('Prepared input mapping changes model/mode/polymer lengths')
        rows.append({'attempt':row,'backend':backend,'input_task':task,
                     'output_key':digest(row['attempt_id'])[:24]})
    if len(rows)!=96 or len({r['output_key'] for r in rows})!=96:raise ValueError('Unchanged96-draw denominator mismatch')
    return rebuilt,rows


def inventory(args):
    if file_sha(args.input_plan)!=INPUT_PLAN_SHA:raise ValueError('Reviewed native input plan changed')
    protocol=read(args.protocol);inputs=read(args.input_plan)
    # Input preparation predates final runtime freeze; only runtime/status fields may differ.
    original=read(checked({'path':inputs['benchmark_proposal'],'sha256':inputs['benchmark_proposal_sha256']}))
    for field in ('cases','models','joint_sample_seeds','source_pairs_sha256','source_split_sha256','downstream_stage','rfd4_sampling'):
        if protocol[field]!=original[field]:raise ValueError('Frozen cases/counts differ from CPU preparation proposal')
    for field in ('steps','sequence_readout','batch_size','partial_diffusion'):
        if protocol['rfd3na_sampling'][field]!=original['rfd3na_sampling'][field]:raise ValueError('RFD3 declared sampling budget changed')
    plan,rows=map_inputs(protocol,inputs)
    validate=input_validator();audits={}
    for row in rows:
        task=row['input_task']
        if task['id'] not in audits:audits[task['id']]=validate(task)
        row['native_input_receipt']=reference(Path(task['receipt']))
        row['native_input_audit']=audits[task['id']]
    out=fresh(args.output)
    plan['protocol_sha256']=file_sha(args.protocol);write_json(out/'planned_attempts.json',plan)
    manifest={'schema_version':'retro_gan.joint_dispatch.v1','protocol':reference(args.protocol),
        'input_plan':reference(args.input_plan),'planned':reference(out/'planned_attempts.json'),
        'status':'ready_for_runtime_review','native_generation_authorized':False,
        'implementation':reference(Path(__file__)),'attempt_runner':reference(RUNNER),
        'native_implementations':{k:reference(v) for k,v in NATIVE_IMPLEMENTATIONS.items()},
        'input_validator':reference(INPUT_VALIDATOR),'attempts':rows,
        'unchanged_draws':96,'joint_draws':64,'monomer_draws':32,
        'unique_native_inputs':len(audits),'full_paired_index_rows':plan['paired_attempt_count']}
    write_json(out/'dispatch.json',manifest)
    print(json.dumps({k:manifest[k] for k in ('status','unchanged_draws','unique_native_inputs','full_paired_index_rows')}))


def normalized_runtime(backend, runtime):
    """Only paths and the predeclared draw seed vary across cases; sampling defaults cannot."""
    cfg=copy.deepcopy(runtime['resolved_inference_config'])
    for field in ('inputs','out_dir','seed'):
        if field not in cfg:raise ValueError('Runtime missing dynamic identity field: '+field)
        cfg[field]='<bound-per-attempt>'
    if backend=='rfd3na':
        cfg['ckpt_path']='<verified-pristine-checkpoint>'
        return {'config':cfg,'fabric_precision_class':runtime['fabric_precision_class'],
                'fabric_precision_value':runtime['fabric_precision_value'],'parameter_dtypes':runtime['parameter_dtypes']}
    if backend!='rfd4':raise ValueError('Unsupported unchanged backend')
    cfg['hf_ckpt_path']='<verified-pristine-bundle>'
    cfg['generation']['val_set_name_override']='<bound-per-attempt>'
    return {'config':cfg,'load_time_nn_overrides':runtime['load_time_nn_overrides'],
            'parameter_dtypes':runtime['parameter_dtypes']}


def validate_runtime(backend, runtime, protocol, seed):
    cfg=runtime['resolved_inference_config']
    if cfg.get('seed')!=seed or cfg.get('skip_existing') is not False:raise ValueError('Runtime seed/retry policy mismatch')
    if backend=='rfd3na':
        if (cfg.get('diffusion_batch_size')!=1 or cfg.get('n_batches')!=1
                or cfg.get('read_sequence_from_sequence_head') is not False
                or cfg['inference_sampler']['num_timesteps']!=protocol['rfd3na_sampling']['steps']
                or cfg['inference_sampler'].get('kind')!='default'):
            raise ValueError('RFD3 native sampling differs from reviewed full-noise budget')
    elif backend=='rfd4':
        args=cfg['generation']['args']
        if (cfg.get('num_replicates')!=1 or cfg.get('batch_size')!=1 or cfg.get('precision')!='bf16-mixed'
                or args['nsteps']!=protocol['rfd4_sampling']['steps'] or args['guidance_w']!=protocol['rfd4_sampling']['guidance_weight']
                or any(args.get(k) is not None for k in ('partial_t_backbone','partial_t_latent','partial_trajectory_fraction_steps'))
                or args.get('inverse_folding') is not False or cfg.get('adapter_path') is not None
                or runtime.get('full_simulation_calls')!=1 or runtime.get('partial_simulation_calls')!=0):
            raise ValueError('RFD4 native sampling differs from reviewed unchanged full-noise budget')
        if sum(n*(recycles) for n,recycles in cfg['generation']['n_recycle_schedule'])!=protocol['rfd4_sampling']['nominal_trunk_passes']:
            raise ValueError('RFD4 native trunk-pass budget changed')
    else:raise ValueError('Unsupported unchanged backend')
    return normalized_runtime(backend,runtime)


def verify_run(row,run,protocol,expected_runtime=None,pilot_software=None,implementation_sha256=None):
    execution=read(run/'execution.json');runtime=read(run/'resolved_runtime.json')
    if execution.get('adapted') is not False or execution.get('exit_code')!=0 or execution.get('seed')!=row['attempt']['seed'] or execution.get('samples')!=1:
        raise ValueError('Native draw not a completed unchanged planned seed/sample')
    task=row['input_task'];prepared=Path(task['prepared']);expected=expected_lengths(row['attempt'])
    if row['backend']=='rfd4':
        expected_implementation=implementation_sha256 or file_sha(NATIVE_IMPLEMENTATIONS['rfd4'])
        if execution.get('implementation_sha256')!=expected_implementation:
            raise ValueError('RFD4 execution implementation differs from audited native wrapper')
        receipt=read(checked(row['native_input_receipt']))
        if (execution.get('mode')!=row['attempt']['mode'] or execution.get('expected_polymers')!=expected
                or execution.get('prepared_receipt_sha256')!=file_sha(prepared/'receipt.json')
                or execution.get('input_sha256')!=file_sha(prepared/'input.cif') or execution.get('release')!=receipt['release']):
            raise ValueError('RFD4 execution differs from exact mapped native input/release')
    else:
        receipt=read(checked(row['native_input_receipt']))
        if (execution.get('case')!=read(prepared/'case.json') or execution.get('prepared_manifest')!=read(prepared/'manifest.json')
                or execution.get('case',{}).get('expected_polymers')!=expected
                or execution.get('source')!=receipt['source'] or execution.get('checkpoint')!=receipt['checkpoint']
                or execution.get('steps')!=protocol['rfd3na_sampling']['steps']):
            raise ValueError('RFD3 execution differs from exact mapped native input/checkpoint')
    normalized=validate_runtime(row['backend'],runtime,protocol,row['attempt']['seed'])
    if expected_runtime is not None and normalized!=expected_runtime:raise ValueError('Actual sampling/precision configuration changed from frozen full-size pilot')
    if pilot_software is not None and execution.get('software')!=pilot_software:raise ValueError('Native software differs from frozen full-size pilot')
    return execution,normalized


def extract_record(row,run,planned_sha):
    """Preserve known sequences and invalid structures, including unsuccessful native draws."""
    record=empty_record(row['attempt'],'native_attempt_not_completed');record['planned_attempts_sha256']=planned_sha
    execution=run/'execution.json'
    if execution.exists():record.update(execution_receipt_path=str(execution.resolve()),execution_receipt_sha256=file_sha(execution))
    verification=run/'design_verification.json'
    if verification.exists():
        verified=read(verification);designs=verified.get('designs',[])
        if len(designs)==1:
            design=designs[0];path=run/design['file']
            if not path.is_file() or file_sha(path)!=design['sha256']:raise ValueError('Generated structure changed after native verification')
            record.update(structure_path=str(path.resolve()),structure_sha256=design['sha256'])
            for chain in design.get('chains',[]):
                polymer=chain['polymer']
                if polymer not in expected_lengths(row['attempt']):continue
                prefix='rt' if polymer=='protein' else 'rna'
                record[prefix+'_sequence']=chain['sequence'];record[prefix+'_sha256']=chain['sequence_sha256']
                record[polymer+'_chain']=chain['chain'];record[polymer+'_residue_offset']=chain['residue_offset']
            if verified.get('all_expected_outputs_valid') is True:record.update(valid=True,failure_reasons=[])
            else:record['failure_reasons']=sorted(set(record['failure_reasons']+design.get('issues',[])))
    return audit_sequence_lengths(record)


def command_for(row,policy,planned,out):
    backend=policy['backends'][row['backend']]
    cmd=[backend['python'],str(RUNNER),'--planned',str(planned),'--attempt-id',row['attempt']['attempt_id'],
         '--prepared',row['input_task']['prepared'],'--source',backend['source'],'--output',str(out)]
    if row['backend']=='rfd4':cmd+=['--bundle',backend['bundle']]
    else:
        for flag in ('checkpoint','checkpoint_receipt'):cmd+=['--'+flag.replace('_','-'),backend[flag]]
        cmd+=['--preflight-receipt',row['input_task']['receipt']]
    return cmd


def pilot_mapping(backend,actual,pilot):
    row=actual.get(pilot['attempt_id'])
    if (row is None or row['backend']!=backend or row['attempt']['mode']!='joint'
            or row['attempt']['seed']!=17 or expected_lengths(row['attempt'])!={'protein':585,'rna':129}):
        raise ValueError('Reuse must identify the original largest joint seed17 draw')
    return row


def require_execution_scope(backend,attempt_id):
    scope=backend.get('execution_scope')
    if scope not in {'production','registration_only'}:raise ValueError('Explicit backend execution scope required')
    if scope=='registration_only' and attempt_id!=backend['reused_pilot']['attempt_id']:
        raise ValueError('Backend is authorized only to register its original pilot; production unavailable')


def verified_backend_environment(backend,manifest):
    """Use only the reviewed project snapshot and observe imports in the actual interpreter."""
    snapshot=Path(backend['source_snapshot']).resolve()
    if checked(manifest['attempt_runner']).resolve()!=snapshot/'scripts/run_joint_benchmark_attempt.py':
        raise ValueError('Attempt runner is outside the frozen source snapshot')
    expected={}
    for name,filename in [('rfd3na','joint_diffusion.py'),('rfd4','joint_rfd4_run.py')]:
        ref=manifest['native_implementations'][name];path=checked(ref).resolve()
        if path!=snapshot/'src/retro_gan/models'/filename:
            raise ValueError('Native project module is outside the frozen source snapshot')
        expected['retro_gan.models.'+Path(filename).stem]={'path':str(path),'sha256':ref['sha256']}
    env=os.environ.copy()
    env.update(PYTHONPATH=str(snapshot/'src'),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
    code="""import hashlib,importlib,json,os,sys
from pathlib import Path
expected=json.load(sys.stdin);actual={}
for name,wanted in expected.items():
    module=importlib.import_module(name);path=Path(module.__file__).resolve()
    actual[name]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    if actual[name]!=wanted:raise RuntimeError('Native project import differs from frozen snapshot: '+name)
print(json.dumps({'modules':actual,'python':sys.executable,'PYTHONPATH':os.environ['PYTHONPATH'],'PYTHONNOUSERSITE':os.environ['PYTHONNOUSERSITE']}))
"""
    result=subprocess.run([backend['python'],'-P','-c',code],input=json.dumps(expected),
                          env=env,text=True,capture_output=True,check=True)
    return env,json.loads(result.stdout)


def dispatch(args):
    manifest=read(args.dispatch);planned=checked(manifest['planned']);plan=read(planned);protocol=plan['protocol']
    for name in ('implementation','attempt_runner','input_validator','input_plan','protocol'):checked(manifest[name])
    for ref in manifest['native_implementations'].values():checked(ref)
    if protocol['status']!=COMMON_FROZEN_STATUS:raise ValueError('Common benchmark design has not been frozen')
    rebuilt,expected_rows=map_inputs(protocol,read(checked(manifest['input_plan'])))
    if any(plan[k]!=rebuilt[k] for k in ('attempts','monomer_attempts')):raise ValueError('Full planned denominator changed')
    actual={r['attempt']['attempt_id']:r for r in manifest['attempts']}
    if len(actual)!=96 or set(actual)!={r['attempt']['attempt_id'] for r in expected_rows}:raise ValueError('Dispatch attempt set changed')
    for expected in expected_rows:
        row=actual[expected['attempt']['attempt_id']]
        if any(row[k]!=expected[k] for k in ('attempt','backend','input_task','output_key')):raise ValueError('Dispatch changed deterministic metadata/input mapping')
    row=actual.get(args.attempt_id)
    if row is None:raise ValueError('Only unchanged joint/monomer draws may be dispatched')
    resource_gate=require_backend_resource(protocol,row['backend'])
    policy=read(args.runtime_policy)
    if (policy.get('status')!='frozen_for_ready_backends' or policy.get('dispatch_sha256')!=file_sha(args.dispatch)
            or policy.get('protocol_sha256')!=file_sha(checked(manifest['protocol']))):raise ValueError('Runtime policy is not bound to this frozen dispatch/protocol')
    backend=policy['backends'][row['backend']]
    require_execution_scope(backend,args.attempt_id)
    for path,digest_sha in backend['pinned_files'].items():
        if file_sha(path)!=digest_sha:raise ValueError('Reviewed runtime source changed: '+path)
    # Every backend needs its actual full-size pilot registered before any other draw.
    pilot=backend['reused_pilot'];pilot_row=pilot_mapping(row['backend'],actual,pilot)
    if (pilot['files']['execution.json']!=resource_gate['execution']['sha256']
            or pilot['files']['resolved_runtime.json']!=resource_gate['runtime']['sha256']):
        raise ValueError('Runtime policy substitutes another resource pilot')
    pilot_run=Path(pilot['run_directory'])
    for name in ('execution.json','resolved_runtime.json','design_verification.json'):
        if file_sha(pilot_run/name)!=pilot['files'][name]:raise ValueError('Registered full-size pilot changed')
    implementation_sha=manifest['native_implementations'][row['backend']]['sha256']
    pilot_execution,pilot_runtime=verify_run(pilot_row,pilot_run,protocol,implementation_sha256=implementation_sha)
    if backend['normalized_runtime']!=pilot_runtime or resource_gate['normalized_runtime']!=pilot_runtime:
        raise ValueError('Declared runtime differs from actual frozen pilot/common protocol')
    checked(row['native_input_receipt']);input_validator()(row['input_task'])
    backend_environment,source_verification=verified_backend_environment(backend,manifest)
    root=Path(policy['output_root']);root.mkdir(parents=True,exist_ok=True)
    out=root/row['output_key'];out.mkdir(exist_ok=False)  # Durable exclusive reservation: never retry this draw.
    receipt={'status':'started','attempt_id':args.attempt_id,'dispatch_sha256':file_sha(args.dispatch),
             'runtime_policy_sha256':file_sha(args.runtime_policy),'native_sampling_called':False,
             'backend_source_verification':source_verification,
             'reused_pilot':args.attempt_id==pilot['attempt_id']}
    write_json(out/'dispatch_execution.json',receipt)
    run=pilot_run if receipt['reused_pilot'] else out/'native_attempt/run';error=None
    try:
        if not receipt['reused_pilot']:
            command=command_for(row,policy,planned,out/'native_attempt');receipt['command']=command;receipt['native_sampling_called']=True
            write_json(out/'dispatch_execution.json',receipt)
            with (out/'attempt.log').open('x') as log:result=subprocess.run(command,env=backend_environment,stdout=log,stderr=subprocess.STDOUT)
            receipt['subprocess_returncode']=result.returncode
        execution,_=verify_run(row,run,protocol,pilot_runtime,pilot_execution['software'],implementation_sha)
        record=extract_record(row,run,file_sha(planned))
        if receipt.get('subprocess_returncode',0)!=0:raise ValueError('Attempt wrapper failed; raw output retained')
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
        try:record=extract_record(row,run,file_sha(planned))
        except Exception as extraction:
            record=empty_record(row['attempt'],'native_output_unreadable');record['planned_attempts_sha256']=file_sha(planned)
            record['output_read_error']=f'{type(extraction).__name__}: {extraction}'
        record.update(valid=False,error=error,failure_reasons=sorted(set(record['failure_reasons']+['native_execution_or_runtime_validation_failure'])))
    record['dispatch_receipt_path']=str((out/'dispatch_execution.json').resolve())
    receipt.update(status='completed' if record['valid'] else 'failed_attempt_retained',error=error)
    write_json(out/'dispatch_execution.json',receipt);record['dispatch_receipt_sha256']=file_sha(out/'dispatch_execution.json')
    record['reused_registered_pilot']=receipt['reused_pilot']
    audit_sequence_lengths(record)
    write_json(out/'attempt.json',record);(out/'output_records.jsonl').write_text(json.dumps(record,sort_keys=True)+'\n')
    print(json.dumps({'attempt_id':args.attempt_id,'valid':record['valid'],'reused':receipt['reused_pilot']}))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('inventory')
    for flag in ('protocol','input-plan','output'):q.add_argument('--'+flag,type=Path,required=True)
    q.set_defaults(func=inventory)
    q=sub.add_parser('run')
    for flag in ('dispatch','runtime-policy'):q.add_argument('--'+flag,type=Path,required=True)
    q.add_argument('--attempt-id',required=True);q.set_defaults(func=dispatch)
    a=p.parse_args();a.func(a)


if __name__=='__main__':main()
