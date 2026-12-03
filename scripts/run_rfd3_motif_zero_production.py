#!/usr/bin/env python3
"""Disabled-until-reviewed RFD3 runtime variant; fixed draws and exclusive reservations.

The capacity runner and queued snapshots are never edited or monkeypatched.
Only its unchanged proof validator and constants are imported. Native execution
below is explicit and reports this wrapper's own identity.
"""
import argparse
from contextlib import ExitStack
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import re
import time

from retro_gan.models.joint_diffusion import (file_sha, fresh, write_json,
    verify_source, verify_checkpoint, validate_case, extract_cif, PARSER_FIXTURE_SHA)
from retro_gan.models.joint_benchmark import empty_record, audit_sequence_lengths
from retro_gan.models.rfd3_zero_mask import zero_mask_sinusoidal
import run_rfd3_motif_zero_capacity as capacity

PLAN_SHA=capacity.PLAN_SHA
COMMON_SHA=capacity.COMMON_SHA
HELPER_SHA=capacity.HELPER_SHA
BASELINE_PROJECT_SHA=capacity.BASELINE_PROJECT_SHA
CAPACITY_WRAPPER_SHA='ffd631fa66f625509cf0d864e6f3dc0d49c419d0fa533be0d943eeaf9af3cf5f'
DISPATCH_SHA='b1e46e860ed711a69c9af652085b931c06067eeec47e32ff2c404853df1fe305'
POLICY_SHA='cb44dcd0830b3792b252ef8618fa15fa1bf02f4b24849c2537d79445f0e9a367'
PROOF_SHA='2c1b3e652c99f4c1f0268c1341fdb497bb5f7aa2cf8231c6d95dcb249c592688'
ORIGINAL_ID='length_a3466609b01fd31f:rfd3na_unchanged:joint:17'
CAPACITY_ID=capacity.ATTEMPT_ID
REUSED_IDS={ORIGINAL_ID,CAPACITY_ID}
VARIANT='motif_empty_mask_boundary_v3'
RESERVATIONS=Path('outputs/matched-joint-production-reservations/rfd3-motif-zero-v3')
OUTPUT_ROOT=Path('outputs/matched-joint-rfd3-production-v3')
SOFTWARE_PACKAGES=('torch','atomworks','rc-foundry','lightning','biotite')
PRODUCTION_MIN_GPU_BYTES=40_000_000_000


def read(path):return json.loads(Path(path).read_text())
def reference(path):return {'path':str(path),'sha256':file_sha(path)}


def imported_helper_source(function):
    """Resolve the reviewed implementation beneath standard functools decorators."""
    return Path(inspect.getsourcefile(inspect.unwrap(function))).resolve()


def validate_software(actual,expected):
    if set(actual)!=set(SOFTWARE_PACKAGES) or set(expected)!=set(SOFTWARE_PACKAGES) or actual!=expected:
        raise ValueError('Actual software versions differ from verified capacity runtime')
    return actual


def validate_production_gpu(name,total_memory):
    if 'A100' not in name or total_memory<PRODUCTION_MIN_GPU_BYTES:
        raise ValueError('Production requires an A100 with at least40GB; capacity proof remains the original80GB run')


def checked(ref,required_sha=None):
    if not isinstance(ref,dict) or set(ref)!={'path','sha256'}:
        raise ValueError('Missing exact artifact reference')
    if not re.fullmatch('[0-9a-f]{64}',ref['sha256']) or (required_sha and ref['sha256']!=required_sha):
        raise ValueError('Unexpected artifact identity')
    path=Path(ref['path'])
    if not path.is_file() or file_sha(path)!=ref['sha256']:raise ValueError('Artifact changed: '+str(path))
    return path


def expected_polymers(row):
    mode=row['mode']
    if mode not in {'joint','protein_only','rna_only'}:raise ValueError('Unsupported fixed draw mode')
    return {k:row[v] for k,v in [('protein','rt_length'),('rna','rna_length')]
            if mode=='joint' or mode==k+'_only'}


def fixed_rows(dispatch,plan):
    rows=[r for r in dispatch['attempts'] if r['backend']=='rfd3na']
    native={r['attempt_id']:r for r in plan['attempts']+plan['monomer_attempts']
            if r['generator']=='rfd3na_unchanged' and r['mode'] in {'joint','protein_only','rna_only'}}
    actual={r['attempt']['attempt_id']:r for r in rows}
    if len(rows)!=48 or len(actual)!=48 or set(actual)!=set(native):raise ValueError('Fixed48 draw set differs')
    if {m:sum(r['attempt']['mode']==m for r in rows) for m in ['joint','protein_only','rna_only']}!={'joint':32,'protein_only':8,'rna_only':8}:
        raise ValueError('Fixed joint/monomer counts differ')
    for key,row in actual.items():
        if row['attempt']!=native[key] or row['native_input_audit']['expected_polymers']!=expected_polymers(native[key]):
            raise ValueError('Dispatch does not match frozen attempt/input mode')
    if not REUSED_IDS<=set(actual):raise ValueError('Both original draws must remain reserved for reuse')
    return actual


def check_input(row):
    prepared=Path(row['input_task']['prepared']);receipt=read(checked(row['native_input_receipt']))
    case=read(prepared/'case.json');manifest=read(prepared/'manifest.json');validate_case(case)
    wanted=expected_polymers(row['attempt'])
    if case['expected_polymers']!=wanted or case['kind']!=('synthetic_joint' if row['attempt']['mode']=='joint' else 'synthetic_monomer'):
        raise ValueError('Native input mode/polymers differ from plan')
    if (receipt['status']!='passed' or receipt['native_polymer_residues']!=wanted
            or any(receipt[k]!=0 for k in ['fixed_sequence_atoms','fixed_coordinate_atoms','fixture_atoms_retained'])
            or receipt['prepared_manifest']!=manifest):raise ValueError('Native all-free input gate differs')
    if (file_sha(prepared/'case.json')!=manifest['case_sha256'] or file_sha(prepared/'input.json')!=manifest['input_sha256']
            or file_sha(prepared/'parser_template.pdb')!=PARSER_FIXTURE_SHA):raise ValueError('Native prepared input bytes changed')
    return prepared,case,receipt


def parse_design(path,wanted,mode):
    monomer=mode in {'protein_only','rna_only'}
    if set(wanted)!=({'protein','rna'} if not monomer else {mode.removesuffix('_only')}):
        raise ValueError('Extraction mode does not match planned polymers')
    return extract_cif(path,wanted,monomer=monomer)


def validate_capacity(refs,row,source,checkpoint,runtime):
    """Actual numerical/resource/output evidence, never a summary-status gate alone."""
    paths={k:checked(refs[k]) for k in ['execution','runtime','verification','record']}
    e=read(paths['execution']);rt=read(paths['runtime']);v=read(paths['verification']);record=read(paths['record'])
    expected={'status':'native_completed','exit_code':0,'adapted':False,'planned_attempt_id':CAPACITY_ID,
        'planned_attempts_sha256':PLAN_SHA,'seed':17,'steps':200,'samples':1,'mode':'joint',
        'implementation_sha256':CAPACITY_WRAPPER_SHA,'optimization_helper_sha256':HELPER_SHA,
        'runtime_variant':VARIANT,'low_memory_mode':False,'source':source,'checkpoint':checkpoint,
        'PYTHONHASHSEED':'17',
        'actual_transformed_atoms':11713,'actual_fixed_sequence_atoms':0,'actual_fixed_coordinate_atoms':0,
        'actual_motif_positions_finite_zero':True,'dense_downstream_calls':{'process_pll':1,'project_pll':1},
        'instance_forward_restored':True,'peak_stats_reset':True,'slurm_job_id':'56966510'}
    for key,value in expected.items():
        if e.get(key)!=value:raise ValueError('Capacity evidence mismatch: '+key)
    if e.get('optimization_proof',{}).get('boundary_receipt_sha256')!=PROOF_SHA:
        raise ValueError('Capacity uses another numerical proof')
    if e.get('optimization_guard_audit',{}).get('fast_calls')!=1 or e['optimization_guard_audit'].get('fallback_calls')!=0:
        raise ValueError('Capacity fast-path evidence differs')
    guard=e['optimization_guard_audit']
    if (guard.get('output_shapes')!=[[11713,11713,16]] or guard.get('output_dtypes')!=['torch.bfloat16']
            or guard.get('dense_downstream_operations_changed') is not False or guard.get('low_memory_mode_enabled') is not False
            or guard.get('source')!=source):raise ValueError('Capacity actual shortcut implementation/shape differs')
    import math
    for key in ['elapsed_seconds','peak_gpu_allocated_bytes','peak_gpu_reserved_bytes','gpu_total_bytes']:
        if not isinstance(e.get(key),(int,float)) or not math.isfinite(e[key]) or e[key]<=0:raise ValueError('Missing actual capacity resource: '+key)
    if e['gpu_total_bytes']<80_000_000_000 or e['peak_gpu_reserved_bytes']>e['gpu_total_bytes'] or e['peak_gpu_allocated_bytes']>e['peak_gpu_reserved_bytes']:
        raise ValueError('Capacity memory evidence inconsistent')
    if (rt['resolved_inference_config'].get('seed')!=17 or rt.get('runtime_variant')!=VARIANT
            or capacity.normalized_config(rt['resolved_inference_config'])!=runtime['config']
            or any(rt.get(k)!=runtime[k] for k in ['fabric_precision_class','fabric_precision_value','parameter_dtypes'])
            or rt.get('implementation_sha256')!=CAPACITY_WRAPPER_SHA
            or rt.get('optimization_helper_sha256')!=HELPER_SHA or rt.get('optimization_proof_sha256')!=PROOF_SHA):
        raise ValueError('Capacity native runtime differs')
    prepared,case,preflight=check_input(row)
    if e['case']!=case or e['prepared_manifest']!=read(prepared/'manifest.json'):raise ValueError('Capacity native input changed')
    if not v.get('all_expected_outputs_valid') or len(v.get('designs',[]))!=1:raise ValueError('Capacity output missing/invalid')
    design=v['designs'][0];structure=paths['execution'].parent/design['file']
    if file_sha(structure)!=design['sha256']:raise ValueError('Capacity structure changed')
    parsed=parse_design(structure,{'protein':467,'rna':225},'joint')
    if not parsed['valid_two_polymer_design']:raise ValueError('Capacity output fails independent extraction')
    if (record.get('attempt_id')!=CAPACITY_ID or record.get('planned_attempts_sha256')!=PLAN_SHA
            or record.get('execution_receipt_sha256')!=file_sha(paths['execution']) or record.get('structure_sha256')!=file_sha(structure)
            or record.get('valid') is not True):raise ValueError('Capacity record identity differs')
    for chain in parsed['chains']:
        prefix='rt' if chain['polymer']=='protein' else 'rna'
        if record.get(prefix+'_sequence')!=chain['sequence'] or record.get(prefix+'_sha256')!=chain['sequence_sha256']:
            raise ValueError('Capacity recorded sequence differs from native output')
    return record



def validate_original_legacy(original,run,parent_review_ref,source,checkpoint):
    """Bind the original legacy draw without inventing a missing wrapper field.

    Its historical execution has only upstream source identity. The separately
    frozen parent audit and runtime-policy file hashes bind the actual draw;
    this does not claim that today's imported wrapper proves historical code.
    """
    execution=read(run/'execution.json');review=read(checked(parent_review_ref))
    required={'execution_sha256':file_sha(run/'execution.json'),
        'runtime_sha256':file_sha(run/'resolved_runtime.json'),
        'structure_sha256':original['structure_sha256']}
    if (review.get('status')!='parent_verified_full_size_RFD3NA_generation'
            or any(review.get(k)!=v for k,v in required.items())
            or original['execution_receipt_sha256']!=required['execution_sha256']):
        raise ValueError('Original legacy draw is not bound to its historical parent audit')
    expected={'source':source,'checkpoint':checkpoint,'adapted':False,'exit_code':0,
        'steps':200,'seed':17,'samples':1}
    if any(execution.get(k)!=v for k,v in expected.items()):
        raise ValueError('Original legacy execution identity/budget differs')
    if (review.get('default_dense_model_path') is not True or review.get('low_memory_mode') is not False
            or any(review.get(k)!=expected[k] for k in ['steps','seed','samples'])
            or review.get('actual_lengths')!={'protein':585,'RNA':129}
            or review.get('successful_capacity_attempt')!=433033):
        raise ValueError('Original historical audit scope differs')
    return {'schema':'legacy_upstream_source_without_project_implementation_field',
        'historical_project_implementation_sha256':None,
        'historical_parent_review':parent_review_ref,**required}


def activate(addendum_path,addendum_sha,activation_path,*,validation_only=False):
    if file_sha(addendum_path)!=addendum_sha:raise ValueError('Addendum hash mismatch')
    add=read(addendum_path)
    if add.get('production_authorized') is not True or add.get('status')!='parent_activated_production':
        raise ValueError('Production remains disabled pending capacity and parent activation')
    activation=read(activation_path)
    allowed={'parent_approved_production'}
    if validation_only:allowed.add('parent_approved_cpu_validation_only')
    if (activation.get('status') not in allowed or activation.get('addendum_sha256')!=addendum_sha
            or activation.get('wrapper_sha256')!=file_sha(__file__)):
        raise ValueError('Independent parent activation does not bind exact addendum/wrapper')
    if add.get('runtime_variant')!=VARIANT or add.get('capacity') is None:raise ValueError('Missing successful v3 capacity')
    if (add.get('production_resources',{}).get('GPU_family')!='A100'
            or add['production_resources'].get('minimum_GPU_bytes')!=PRODUCTION_MIN_GPU_BYTES
            or add['production_resources'].get('40GB_success_measured') is not False):
        raise ValueError('Prospective production GPU resource allowance differs')
    refs=add['refs']
    checked(refs['wrapper'],file_sha(__file__))
    if checked(refs['capacity_wrapper'],CAPACITY_WRAPPER_SHA).resolve()!=Path(capacity.__file__).resolve():raise ValueError('Wrong imported capacity validator')
    helper=checked(refs['helper'],HELPER_SHA);baseline=checked(refs['baseline_project_reference'],BASELINE_PROJECT_SHA)
    if imported_helper_source(zero_mask_sinusoidal)!=helper.resolve():
        raise ValueError('Imported optimization helper is not the reviewed file')
    for function in [file_sha,fresh,write_json,verify_source,verify_checkpoint,validate_case,extract_cif]:
        if Path(inspect.getsourcefile(function)).resolve()!=baseline.resolve():
            raise ValueError('Imported baseline function is not the reviewed file')
    checked(refs['proof_validator'],capacity.EQUIVALENCE_RUNNER_SHA)
    benchmark=checked(refs['benchmark_records'])
    for function in [empty_record,audit_sequence_lengths]:
        if Path(inspect.getsourcefile(function)).resolve()!=benchmark.resolve():raise ValueError('Imported record helper differs')
    checked(refs['proof'],PROOF_SHA)
    plan=read(checked(refs['planned'],PLAN_SHA));dispatch=read(checked(refs['dispatch'],DISPATCH_SHA))
    policy=read(checked(refs['original_runtime_policy'],POLICY_SHA));checked(refs['common_protocol'],COMMON_SHA)
    if plan['protocol_sha256']!=COMMON_SHA:raise ValueError('Common protocol changed')
    rows=fixed_rows(dispatch,plan);backend=policy['backends']['rfd3na'];runtime=backend['normalized_runtime']
    # Check every native input before opening any production reservation.
    inputs={key:check_input(row) for key,row in rows.items()}
    source=verify_source(Path(backend['source']));checkpoint=read(backend['checkpoint_receipt'])
    for _,_,receipt in inputs.values():
        if receipt['source']!=source or receipt['checkpoint']!=checkpoint:raise ValueError('Input source/checkpoint mismatch')
    proof=capacity.require_equivalence(refs['proof']['path'],PROOF_SHA,source,checkpoint,runtime)
    verify_checkpoint(Path(backend['checkpoint']),Path(backend['checkpoint_receipt']))
    capacity_software=read(checked(add['capacity']['execution']))['software']
    validate_software({name:importlib.metadata.version(name) for name in SOFTWARE_PACKAGES},capacity_software)
    capacity_record=validate_capacity(add['capacity'],rows[CAPACITY_ID],source,checkpoint,runtime)
    review=read(checked(add['capacity_parent_review']))
    if (review.get('status')!='parent_verified_capacity_pass'
            or review.get('execution_sha256')!=add['capacity']['execution']['sha256']
            or review.get('runtime_sha256')!=add['capacity']['runtime']['sha256']
            or review.get('structure_sha256')!=capacity_record['structure_sha256']):
        raise ValueError('Capacity parent review does not bind actual successful draw')
    # Preserve the separately reviewed, unoptimized original draw byte-for-byte.
    original_path=checked(add['original_record']);original=read(original_path)
    relocation=read(checked(add['original_relocation']))
    raw_original=read(checked(relocation['source_record_file']))
    if checked(relocation['derived_record']).resolve()!=original_path.resolve():raise ValueError('Portable original record mapping differs')
    allowed={'structure_path','execution_receipt_path','dispatch_receipt_path'}
    if set(relocation['only_changed_fields'])!=allowed:raise ValueError('Unexpected original-record relocation fields')
    mapped=dict(raw_original)
    for key,change in relocation['only_changed_fields'].items():
        if mapped[key]!=change['original']:raise ValueError('Original path differs from explicit relocation')
        mapped[key]=change['portable']
    if mapped!=original:raise ValueError('Portable record has unapproved changes')
    if original.get('attempt_id')!=ORIGINAL_ID or original.get('planned_attempts_sha256')!=PLAN_SHA or not original.get('valid'):
        raise ValueError('Original H200 record differs')
    original_gate=backend['reused_pilot'];run=Path(original_gate['run_directory'])
    for name,h in original_gate['files'].items():
        if file_sha(run/name)!=h:raise ValueError('Original H200 receipt changed')
    original_identity=validate_original_legacy(original,run,add['original_parent_review'],source,checkpoint)
    if file_sha(Path(original['structure_path']))!=original['structure_sha256']:raise ValueError('Original H200 structure changed')
    return {'addendum':add,'rows':rows,'plan':plan,'backend':backend,'runtime':runtime,'source':source,
        'checkpoint':checkpoint,'proof':proof,'inputs':inputs,'capacity_software':capacity_software,
        'original_legacy_identity':original_identity,'validation_only':validation_only,'reused':{ORIGINAL_ID:original,CAPACITY_ID:capacity_record},
        'addendum_sha256':addendum_sha,'activation_sha256':file_sha(activation_path)}


def reserve(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as handle:json.dump(payload,handle,indent=2)


def register_reuses(context):
    """Registration records original identities; this action never constructs a model."""
    if context.get('validation_only'):raise ValueError('CPU-validation approval cannot register production')
    remaining=[row for key,row in context['rows'].items() if key not in REUSED_IDS]
    if len(remaining)!=46:raise ValueError('Registration must preserve exactly46 remaining draws')
    for key in REUSED_IDS:
        output_key=context['rows'][key]['output_key']
        if (OUTPUT_ROOT/output_key).exists() or (RESERVATIONS/(output_key+'.json')).exists():
            raise ValueError('Existing original-draw registration/reservation retained')
    for key in sorted(REUSED_IDS):
        row=context['rows'][key];out=OUTPUT_ROOT/row['output_key'];record=context['reused'][key]
        if out.exists():raise ValueError('Existing registration preserved; no retry')
        reservation=RESERVATIONS/(row['output_key']+'.json')
        receipt={'attempt_id':key,'status':'registered_original_draw','native_sampling_called':False,
            'actual_execution_receipt_sha256':record['execution_receipt_sha256'],
            'actual_runtime_variant':'original_unoptimized' if key==ORIGINAL_ID else VARIANT,
            'registration_implementation_sha256':file_sha(__file__),'optimization_addendum_sha256':context['addendum_sha256']}
        reserve(reservation,receipt);fresh(out)
        (out/'output_records.jsonl').write_text(json.dumps(record,sort_keys=True)+'\n')
        write_json(out/'registration.json',receipt)
    mapping={'status':'registered_and_ready_for_separate_GPU_review','planned_sha256':PLAN_SHA,
        'optimization_addendum_sha256':context['addendum_sha256'],'implementation_sha256':file_sha(__file__),
        'original_draws_registered':sorted(REUSED_IDS),'draws':remaining,
        'remaining_draws':46,'native_sampling_called':False,'GPU_submission_authorized':False}
    reserve(OUTPUT_ROOT/'remaining_draws.json',mapping)


def require_reuses(context):
    for key in REUSED_IDS:
        out=OUTPUT_ROOT/context['rows'][key]['output_key'];record=read(out/'output_records.jsonl');registration=read(out/'registration.json')
        reservation=read(RESERVATIONS/(context['rows'][key]['output_key']+'.json'))
        if (reservation!=registration or registration.get('attempt_id')!=key
                or registration.get('status')!='registered_original_draw'
                or registration.get('registration_implementation_sha256')!=file_sha(__file__)
                or registration.get('actual_execution_receipt_sha256')!=record.get('execution_receipt_sha256')
                or registration.get('actual_runtime_variant')!=('original_unoptimized' if key==ORIGINAL_ID else VARIANT)
                or record!=context['reused'][key] or registration.get('native_sampling_called') is not False
                or registration.get('optimization_addendum_sha256')!=context['addendum_sha256']):
            raise ValueError('Both existing draws must be registered exactly once first')


def native_draw(context,attempt_id,threads):
    """Standalone native execution; no source rewriting or capacity globals patching."""
    if context.get('validation_only'):raise ValueError('CPU-validation approval cannot sample production')
    if attempt_id in REUSED_IDS:raise ValueError('Original/capacity draw can only be registered, never sampled again')
    if attempt_id not in context['rows']:raise ValueError('Attempt is outside fixed48')
    require_reuses(context)
    mapped=context['rows'][attempt_id];row=mapped['attempt'];prepared,case,preflight=context['inputs'][attempt_id]
    expected_runtime=context['runtime'];proof=context['proof'];backend=context['backend']
    source=Path(backend['source']);checkpoint_path=Path(backend['checkpoint']);seed=row['seed']
    verify_checkpoint(checkpoint_path,Path(backend['checkpoint_receipt']))
    out=OUTPUT_ROOT/mapped['output_key']
    if out.exists():raise ValueError('Existing draw output retained; no retries')
    # Also reject prior draws recorded by the old unchanged dispatcher.
    if (Path(context['addendum']['original_output_root'])/mapped['output_key']).exists():
        raise ValueError('Prior dispatcher reservation exists; do not duplicate a draw')
    reservation_path=RESERVATIONS/(mapped['output_key']+'.json')
    reservation={'status':'reserved','attempt_id':attempt_id,'planned_sha256':PLAN_SHA,
        'output':str(out.resolve()),'implementation_sha256':file_sha(__file__),
        'optimization_addendum_sha256':context['addendum_sha256'],'no_retry':True}
    reserve(reservation_path,reservation);fresh(out)
    started=time.monotonic();stack=ExitStack();handles=[];network=None;initializer=None
    record=empty_record(row,'native_attempt_not_completed');record['planned_attempts_sha256']=PLAN_SHA
    execution={'status':'started','task':'unchanged_foundation_guarded_motif_empty_mask_production_draw','adapted':False,
        'case':case,'prepared_manifest':read(prepared/'manifest.json'),'source':context['source'],'checkpoint':context['checkpoint'],
        'seed':seed,'steps':200,'samples':1,'mode':row['mode'],'expected_polymers':expected_polymers(row),'low_memory_mode':False,
        'implementation_sha256':file_sha(__file__),'baseline_project_reference_sha256':BASELINE_PROJECT_SHA,
        'runtime_variant':VARIANT,'optimization_helper_sha256':HELPER_SHA,'optimization_proof':proof,
        'optimization_addendum_sha256':context['addendum_sha256'],'parent_activation_sha256':context['activation_sha256'],
        'production_resource_allowance':context['addendum']['production_resources'],
        'planned_attempt_id':attempt_id,'planned_attempts_sha256':PLAN_SHA,'PYTHONHASHSEED':os.environ.get('PYTHONHASHSEED'),
        'optimizer_steps':0,'reference_embedder_changed':False,'dense_downstream_changed':False,
        'peak_stats_reset':False,'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
    write_json(out/'execution.json',execution);write_json(out/'attempt.json',record)
    try:
        import torch
        if torch.__version__!=proof['torch_version']:raise ValueError('Torch differs from numerical equivalence proof')
        import rfd3na
        if not Path(rfd3na.__file__).resolve().is_relative_to(source.resolve()):raise ValueError('Imported native model is outside pinned source')
        from hydra import compose,initialize_config_dir
        from omegaconf import OmegaConf
        from rfd3na.engine import RFD3InferenceConfig,RFD3InferenceEngine
        from rfd3na._core.training.EMA import EMA
        from rfd3na.model.RFD3 import RFD3
        if (os.environ.get('RFD3_LOW_MEMORY_MODE') not in (None,'0') or os.environ.get('PYTHONHASHSEED')!='17'
                or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported()):
            raise ValueError('Exact single-GPU/default-memory environment and hash seed17 required')
        gpu=torch.cuda.get_device_properties(0)
        validate_production_gpu(gpu.name,gpu.total_memory)
        torch.set_num_threads(threads)
        actual_software=validate_software({name:importlib.metadata.version(name) for name in SOFTWARE_PACKAGES},context['capacity_software'])
        execution.update(gpu_name=gpu.name,gpu_total_bytes=gpu.total_memory,imported_native_module=str(Path(rfd3na.__file__).resolve()),
            software=actual_software)
        overrides=[f'inputs={prepared.resolve()/"input.json"}',f'out_dir={out.resolve()/"native"}',f'ckpt_path={checkpoint_path.resolve()}',
            f'seed={seed}','diffusion_batch_size=1','n_batches=1','inference_sampler.num_timesteps=200','read_sequence_from_sequence_head=False',
            'prevalidate_inputs=True','skip_existing=False','dump_trajectories=False','output_full_json=True','low_memory_mode=False']
        with initialize_config_dir(config_dir=str(source.resolve()/'models/rfd3na/configs'),version_base='1.3'):
            cfg=OmegaConf.to_container(compose(config_name='inference',overrides=overrides),resolve=True)
        if capacity.normalized_config(cfg)!=expected_runtime['config']:raise ValueError('Native sampling differs from frozen runtime')
        run_keys={'inputs','out_dir','n_batches'}
        engine=RFD3InferenceEngine(**RFD3InferenceConfig(**{k:v for k,v in cfg.items() if k not in run_keys|{'_target_'}}))
        initialize=engine.initialize;counts={'process_pll':0,'project_pll':0}
        def counter(name):
            def counted(*unused):counts[name]+=1
            return counted
        def initialized():
            nonlocal network,initializer
            train_cfg=initialize()
            if network is not None:return train_cfg
            network=engine.trainer.state['model'];dtypes={}
            for parameter in network.parameters():dtypes[str(parameter.dtype)]=dtypes.get(str(parameter.dtype),0)+parameter.numel()
            if hasattr(network,'module'):network=network.module
            if not isinstance(network,EMA) or network.training:raise ValueError('Official EMA inference shadow required')
            network=network.shadow
            if type(network) is not RFD3 or network.training or network.token_initializer.use_chunked_pll:
                raise ValueError('Unchanged dense native initializer required')
            precision=engine.trainer.fabric._precision
            runtime={'resolved_inference_config':cfg,'fabric_precision_class':type(precision).__name__,
                'fabric_precision_value':str(getattr(precision,'precision',None)),'parameter_dtypes':dtypes,
                'runtime_variant':VARIANT,'implementation_sha256':file_sha(__file__),
                'optimization_helper_sha256':HELPER_SHA,'optimization_proof_sha256':PROOF_SHA,
                'optimization_addendum_sha256':context['addendum_sha256']}
            for key in ['fabric_precision_class','fabric_precision_value','parameter_dtypes']:
                if runtime[key]!=expected_runtime[key]:raise ValueError('Native precision/architecture differs: '+key)
            write_json(out/'resolved_runtime.json',runtime)
            initializer=network.token_initializer
            def inspect_features(module,inputs):
                f=inputs[0];expected_atoms=sum(n*(14 if k=='protein' else 23) for k,n in expected_polymers(row).items())
                execution['actual_transformed_atoms']=len(f['motif_pos'])
                execution['actual_fixed_sequence_atoms']=int(f['is_motif_atom_with_fixed_seq'].sum())
                execution['actual_fixed_coordinate_atoms']=int(f['is_motif_atom_with_fixed_coord'].sum())
                execution['actual_motif_positions_finite_zero']=bool(torch.isfinite(f['motif_pos']).all()) and not bool((f['motif_pos']!=0).any())
                if (execution['actual_transformed_atoms']!=expected_atoms or execution['actual_fixed_sequence_atoms']
                        or execution['actual_fixed_coordinate_atoms'] or not execution['actual_motif_positions_finite_zero']):
                    raise ValueError('Actual native all-free transformed features differ from planned polymers')
                write_json(out/'execution.json',execution)
            handles.append(initializer.register_forward_pre_hook(inspect_features))
            handles.extend(getattr(initializer,n).register_forward_hook(counter(n)) for n in counts)
            execution['optimization_guard_audit']=stack.enter_context(zero_mask_sinusoidal(initializer.motif_pos_embedder,source))
            return train_cfg
        engine.initialize=initialized
        torch.cuda.reset_peak_memory_stats();execution['peak_stats_reset']=True
        engine.run(**{k:v for k,v in cfg.items() if k in run_keys});torch.cuda.synchronize()
        if (execution.get('optimization_guard_audit',{}).get('fast_calls')!=1
                or execution['optimization_guard_audit']['fallback_calls']!=0 or counts!={'process_pll':1,'project_pll':1}):
            raise ValueError('Actual motif shortcut/downstream operation audit differs')
        execution.update(status='native_completed',exit_code=0,dense_downstream_calls=counts)
    except Exception as exc:
        execution.update(status='failed_attempt_retained',exit_code=1,error=f'{type(exc).__name__}: {exc}')
    finally:
        if 'torch' in locals() and torch.cuda.is_initialized():
            try:execution.update(peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
            except Exception as error:execution['memory_counter_error']=repr(error)
        stack.close()
        for handle in handles:handle.remove()
        if initializer is not None:
            execution['instance_forward_restored']='forward' not in initializer.motif_pos_embedder.__dict__
            if not execution['instance_forward_restored']:
                execution.update(status='failed_attempt_retained',exit_code=1,error='Motif override was not restored')
        execution['elapsed_seconds']=time.monotonic()-started
        write_json(out/'execution.json',execution)
    finalize_draw(out,row,execution,record,context)
    reservation.update(status='completed' if record['valid'] else 'failed_attempt_retained',execution_sha256=file_sha(out/'execution.json'))
    write_json(reservation_path,reservation)
    if not record['valid']:raise RuntimeError('Draw failed; exact planned attempt retained without retry')


def finalize_draw(out,row,execution,record,context):
    """Extract only the explicitly planned polymers; failed outputs stay accountable."""
    if (execution['mode']!=row['mode'] or execution['expected_polymers']!=expected_polymers(row)
            or execution['implementation_sha256']!=file_sha(__file__) or execution['runtime_variant']!=VARIANT
            or execution['optimization_addendum_sha256']!=context['addendum_sha256']):
        raise ValueError('Output extraction identity differs from actual native wrapper/mode')
    designs=[];valid_key='valid_two_polymer_design' if row['mode']=='joint' else 'valid_single_polymer_design'
    for path in sorted((out/'native').rglob('*.cif*')):
        design={'file':str(path.relative_to(out)),'sha256':file_sha(path)}
        try:design.update(parse_design(path,expected_polymers(row),row['mode']))
        except Exception as exc:design.update({valid_key:False,'issues':['output_parse_error'],'error':repr(exc)})
        designs.append(design)
    valid=len(designs)==1 and designs[0].get(valid_key) is True
    write_json(out/'design_verification.json',{'attempted_samples':1,'output_structures':len(designs),'designs':designs,'all_expected_outputs_valid':valid,'mode':row['mode']})
    if len(designs)==1:
        design=designs[0];record.update(structure_path=str((out/design['file']).resolve()),structure_sha256=design['sha256'])
        for chain in design.get('chains',[]):
            if chain['polymer'] not in expected_polymers(row):continue
            prefix='rt' if chain['polymer']=='protein' else 'rna'
            record.update({prefix+'_sequence':chain['sequence'],prefix+'_sha256':chain['sequence_sha256'],chain['polymer']+'_chain':chain['chain'],chain['polymer']+'_residue_offset':chain['residue_offset']})
    record.update(valid=execution['exit_code']==0 and valid,execution_receipt_path=str((out/'execution.json').resolve()),
        execution_receipt_sha256=file_sha(out/'execution.json'),runtime_variant=VARIANT,
        actual_implementation_sha256=file_sha(__file__),optimization_helper_sha256=HELPER_SHA,
        optimization_proof_sha256=PROOF_SHA,optimization_addendum_sha256=context['addendum_sha256'])
    record['failure_reasons']=[] if record['valid'] else ['native_execution_or_output_validation_failure']
    audit_sequence_lengths(record);write_json(out/'attempt.json',record)
    (out/'output_records.jsonl').write_text(json.dumps(record,sort_keys=True)+'\n')
    write_json(out/'artifact_hashes.json',{str(p.relative_to(out)):file_sha(p) for p in sorted(out.rglob('*')) if p.is_file()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['validate','register','run'])
    parser.add_argument('--addendum',type=Path,required=True);parser.add_argument('--addendum-sha256',required=True)
    parser.add_argument('--parent-activation',type=Path,required=True)
    parser.add_argument('--attempt-id');parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--validation-output',type=Path)
    args=parser.parse_args();context=activate(args.addendum,args.addendum_sha256,args.parent_activation,validation_only=args.action=='validate')
    if args.action=='register':register_reuses(context)
    elif args.action=='run':native_draw(context,args.attempt_id,args.threads)
    else:
        result={'status':'actual_cpu_validation_passed','fixed_draws':48,'registered_reuse_draws':2,'remaining_eligible_draws':46,
            'native_sampling_called':False,'registrations_created':False,'production_activated':False,
            'actual_software':context['capacity_software'],'implementation_sha256':file_sha(__file__),
            'addendum_sha256':context['addendum_sha256'],'parent_approval_sha256':context['activation_sha256'],
            'native_capacity_output_parsed':True,'capacity_execution_sha256':context['addendum']['capacity']['execution']['sha256'],
            'all48_native_input_receipts_and_files_verified':True,'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
        if args.validation_output:reserve(args.validation_output,result)
        print(json.dumps(result))


if __name__=='__main__':main()
