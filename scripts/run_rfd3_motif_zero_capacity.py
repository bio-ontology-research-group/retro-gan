#!/usr/bin/env python3
"""One predeclared467aa225nt capacity draw, conditional on exact initializer-boundary equivalence.

This is a separate, explicitly identified runtime variant. The original project
runner, foundation source/weights, common plan and production policies stay intact.
"""
import argparse
from contextlib import ExitStack
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import re
import time

from retro_gan.models.joint_diffusion import file_sha,fresh,write_json,verify_source,verify_checkpoint,validate_case,extract_cif
from retro_gan.models.joint_benchmark import empty_record,audit_sequence_lengths
from retro_gan.models.rfd3_zero_mask import zero_mask_sinusoidal

ATTEMPT_ID='length_70f90a018237c35e:rfd3na_unchanged:joint:17'
PLAN_SHA='45cbe50a7ce1355ac27b0658041c85310af7859485f3ab7f3dbc4099e4f6a812'
COMMON_SHA='99d0e89362f0b5dc084c983a563b7b85f14db5ca1e7ae88a804dc971a979fcae'
HELPER_SHA='d318e3acb4c15aaa4b41bc9d583beda832b467c5c088f59c64aa5f7047852824'
BASELINE_PROJECT_SHA='bb607af9a8c16a0bcd7944090dbbec8208f5eaf98c52fca121abfcd83965106f'
EQUIVALENCE_RUNNER_SHA='ca2a3024655c7819fe9fa36593dfc5a55ae15baadc1aaf126fc570157efb142d'
BOUNDARY_PROTOCOL_SHA='ff6e65bb3d2515d3039914539b2b496f9c2a2d11ffdb9a6d5c32ed12ec3494b9'
PROOF_TORCH='2.11.0+cu128'
PREFLIGHT_SHA='2c6169c1283ea8b8e16519c877d7c3eae73438ea54efe671c8a1a296e81dcba2'
INPUT_SHA={'case.json':'c0451c0c5975c1e7f987a34779bf9238e407260bf4ee76a906a3adb3525aaf0e',
 'input.json':'6e2fc215e53c6f7961774285a30f61d428b19abb31c01e2ada7ae630c7272f8f',
 'manifest.json':'740b30b15c99e6ec689577e0b08e4a013e558007ea06f86e18821cd7ef2e443c',
 'parser_template.pdb':'4b5328104654b306f1e48e18f2305760d07f5d8ee9b798107df0760b259d5c95'}
RESERVATION=Path('outputs/matched-joint-capacity-reservations/rfd3-motif-zero-467-225-seed17-v1.json')


def normalized_config(cfg):
    cfg=copy.deepcopy(cfg)
    for field in ('inputs','out_dir','seed'):cfg[field]='<bound-per-attempt>'
    cfg['ckpt_path']='<verified-pristine-checkpoint>'
    return cfg


def require_equivalence(path,expected_sha,expected_source,expected_checkpoint,expected_runtime):
    """Prospective exact initializer criterion; no historical receipt is reclassified."""
    path=Path(path)
    if not isinstance(expected_sha,str) or not re.fullmatch('[0-9a-f]{64}',expected_sha) or not path.is_file():
        raise ValueError('Missing exact successful initializer-boundary receipt/hash')
    if file_sha(path)!=expected_sha:raise ValueError('Initializer-boundary receipt hash differs')
    proof=json.loads(path.read_text())
    expected={'status':'passed','protocol':'initializer-boundary-v2','seed':17,'configured_steps':200,
              'executed_denoiser_calls':0,'samples_generated':0,'low_memory_mode':False,
              'all_initializer_outputs_exact':True,'original_repeat_exact':True,'boundary_stop_observed':True,
              'independent_feature_copies':True,'original_source_input_unchanged':True,'post_input_states_exact':True,
              'initializer_override_restored':True,'motif_override_restored':True,
              'implementation_sha256':EQUIVALENCE_RUNNER_SHA,'helper_sha256':HELPER_SHA,
              'protocol_sha256':BOUNDARY_PROTOCOL_SHA,'torch_version':PROOF_TORCH,
              'fabric_precision':'bf16-mixed','source':expected_source,'source_after':expected_source,
              'checkpoint':expected_checkpoint}
    for key,value in expected.items():
        if proof.get(key)!=value:raise ValueError('Initializer-boundary proof mismatch: '+key)
    # Re-evaluate the exact declared branch predicates; do not trust summary flags.
    import smoke_rfd3_initializer_boundary as boundary
    if file_sha(boundary.__file__)!=EQUIVALENCE_RUNNER_SHA:
        raise ValueError('Reviewed initializer-boundary validator changed')
    boundary.validate_protocol(proof['protocol_content'],HELPER_SHA)
    boundary.bind_verified_identity(proof['protocol_content'],expected_source,expected_checkpoint)
    branches=proof.get('branches',[])
    boundary.assert_equivalent(branches)
    if proof.get('permitted_native_input_change')!=boundary.NATIVE_RESHAPE:
        raise ValueError('Native input-change allowlist differs')
    if proof.get('original_native_input')!=branches[0]['source_input_before']:
        raise ValueError('Original native input record is not bound to branch copies')
    for branch in branches:
        if branch.get('status')!='completed':raise ValueError('Incomplete initializer branch')
        if not re.fullmatch('[0-9a-f]{64}',branch.get('model_before','')):
            raise ValueError('Missing actual model-state digest')
        output=branch['output']
        if output.get('kind')!='dict':raise ValueError('Missing actual initializer tensors')
        items=output.get('items',[])
        if len(items)!=5 or {name for name,_ in items}!={'Q_L_init','C_L','P_LL','S_I','Z_II'}:
            raise ValueError('Missing expected complete initializer outputs')
        for name,tensor in items:
            if (tensor.get('kind')!='tensor' or tensor.get('finite') is not True
                    or not re.fullmatch('[0-9a-f]{64}',tensor.get('sha256',''))
                    or not tensor.get('shape') or len(tensor.get('stride',[]))!=len(tensor['shape'])):
                raise ValueError('Incomplete tensor identity: '+name)
    motif_keys=proof.get('all_false_motif_feature_keys',[])
    if not {'is_motif_atom_with_fixed_seq','is_motif_atom_with_fixed_coord'}<=set(motif_keys):
        raise ValueError('Missing actual all-free motif audit')
    if normalized_config(proof['resolved_inference_config'])!=expected_runtime['config']:
        raise ValueError('Boundary native configuration differs from frozen capacity runtime')
    return {'boundary_receipt_path':str(path.resolve()),'boundary_receipt_sha256':expected_sha,
            'criterion':'exact_initializer_boundary_v2','torch_version':PROOF_TORCH,
            'full_sampler_bitwise_repeatability_claimed':False,
            'historical_whole_sampler_outcomes_reclassified':False}


def prepare_gates(args):
    if file_sha(args.planned)!=PLAN_SHA:raise ValueError('Immutable scientific plan changed')
    plan=json.loads(args.planned.read_text())
    if plan['protocol_sha256']!=COMMON_SHA:raise ValueError('Common protocol binding changed')
    matches=[r for r in plan['attempts'] if r['attempt_id']==ATTEMPT_ID]
    if len(matches)!=1:raise ValueError('Exact prospective capacity draw absent from plan')
    if (matches[0]['rt_length'],matches[0]['rna_length'],matches[0]['seed'])!=(467,225,17):raise ValueError('Capacity lengths/seed changed')
    for name,wanted in INPUT_SHA.items():
        if file_sha(args.prepared/name)!=wanted:raise ValueError('Canonical native input changed: '+name)
    if file_sha(args.preflight_receipt)!=PREFLIGHT_SHA:raise ValueError('Canonical native preflight receipt changed')
    case=json.loads((args.prepared/'case.json').read_text());validate_case(case)
    preflight=json.loads(args.preflight_receipt.read_text())
    if (preflight['status']!='passed' or preflight['native_polymer_residues']!={'protein':467,'rna':225}
            or any(preflight[k]!=0 for k in ('fixed_sequence_atoms','fixed_coordinate_atoms','fixture_atoms_retained'))):
        raise ValueError('Canonical case is not an all-free two-polymer input')
    source=verify_source(args.source)
    if source!=preflight['source']:raise ValueError('Source differs from native input gate')
    checkpoint=json.loads(args.checkpoint_receipt.read_text())
    if checkpoint!=preflight['checkpoint']:raise ValueError('Checkpoint receipt differs from native input gate')
    project=Path(__file__).parents[1]/'src/retro_gan/models'
    if file_sha(project/'rfd3_zero_mask.py')!=HELPER_SHA or file_sha(project/'joint_diffusion.py')!=BASELINE_PROJECT_SHA:
        raise ValueError('Reviewed helper or historical native reference changed')
    runtime=plan['protocol']['backend_resource_gates']['rfd3na']['normalized_runtime']
    proof=require_equivalence(args.equivalence,args.equivalence_sha256,source,checkpoint,runtime)
    # The large checkpoint byte verification follows the cheap missing/failed-proof gate.
    verify_checkpoint(args.checkpoint,args.checkpoint_receipt)
    return plan,matches[0],case,source,checkpoint,runtime,proof


def run(args):
    plan,row,case,source,checkpoint,expected_runtime,proof=prepare_gates(args)
    if args.output.exists():raise ValueError('Refusing existing capacity output')
    RESERVATION.parent.mkdir(parents=True,exist_ok=True)
    reservation={'status':'reserved','attempt_id':ATTEMPT_ID,'planned_sha256':PLAN_SHA,
        'output':str(args.output.resolve()),'proof':proof,'implementation_sha256':file_sha(__file__),'no_retry':True}
    with RESERVATION.open('x') as stream:json.dump(reservation,stream,indent=2)
    out=fresh(args.output);started=time.monotonic();stack=ExitStack();handles=[];network=None;initializer=None
    record=empty_record(row,'native_attempt_not_completed');record['planned_attempts_sha256']=PLAN_SHA
    execution={'status':'started','task':'unchanged_foundation_guarded_motif_empty_mask_capacity_draw','adapted':False,
        'case':case,'prepared_manifest':json.loads((args.prepared/'manifest.json').read_text()),'source':source,'checkpoint':checkpoint,
        'seed':17,'steps':200,'samples':1,'mode':'joint','low_memory_mode':False,
        'implementation_sha256':file_sha(__file__),'baseline_project_reference_sha256':BASELINE_PROJECT_SHA,
        'runtime_variant':'motif_empty_mask_boundary_v3','optimization_helper_sha256':HELPER_SHA,'optimization_proof':proof,
        'optimization_addendum_sha256':None,'production_amendment_status':'pending; this is one separately authorized capacity experiment',
        'planned_attempt_id':ATTEMPT_ID,'planned_attempts_sha256':PLAN_SHA,'PYTHONHASHSEED':os.environ.get('PYTHONHASHSEED'),
        'optimizer_steps':0,'reference_embedder_changed':False,'dense_downstream_changed':False,
        'peak_stats_reset':False,'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
    write_json(out/'execution.json',execution);write_json(out/'attempt.json',record)
    try:
        import torch
        if torch.__version__!=proof['torch_version']:raise ValueError('Capacity Torch runtime differs from the numerical equivalence proof')
        from hydra import compose,initialize_config_dir
        from omegaconf import OmegaConf
        from rfd3na.engine import RFD3InferenceConfig,RFD3InferenceEngine
        from rfd3na._core.training.EMA import EMA
        from rfd3na.model.RFD3 import RFD3
        if (os.environ.get('RFD3_LOW_MEMORY_MODE') not in (None,'0') or os.environ.get('PYTHONHASHSEED')!='17'
                or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported()):raise ValueError('Exact single-GPU/default-memory seeded environment required')
        gpu=torch.cuda.get_device_properties(0)
        if 'A100' not in gpu.name or gpu.total_memory<80_000_000_000:raise ValueError('Reviewed80GB A100 required')
        torch.set_num_threads(args.threads)
        execution.update(gpu_name=gpu.name,gpu_total_bytes=gpu.total_memory,
            software={name:importlib.metadata.version(name) for name in ['torch','atomworks','rc-foundry','lightning','biotite']})
        overrides=[f'inputs={args.prepared.resolve()/"input.json"}',f'out_dir={out.resolve()/"native"}',f'ckpt_path={args.checkpoint.resolve()}',
            'seed=17','diffusion_batch_size=1','n_batches=1','inference_sampler.num_timesteps=200','read_sequence_from_sequence_head=False',
            'prevalidate_inputs=True','skip_existing=False','dump_trajectories=False','output_full_json=True','low_memory_mode=False']
        with initialize_config_dir(config_dir=str(args.source.resolve()/'models/rfd3na/configs'),version_base='1.3'):
            cfg=OmegaConf.to_container(compose(config_name='inference',overrides=overrides),resolve=True)
        if normalized_config(cfg)!=expected_runtime['config']:raise ValueError('Capacity runtime changes a frozen scientific sampling setting')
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
            network=engine.trainer.state['model']
            dtypes={}
            for p in network.parameters():dtypes[str(p.dtype)]=dtypes.get(str(p.dtype),0)+p.numel()
            if hasattr(network,'module'):network=network.module
            if not isinstance(network,EMA) or network.training:raise ValueError('Official EMA inference shadow required')
            network=network.shadow
            if type(network) is not RFD3 or network.training or network.token_initializer.use_chunked_pll:
                raise ValueError('Unchanged dense native initializer required')
            precision=engine.trainer.fabric._precision
            runtime={'resolved_inference_config':cfg,'fabric_precision_class':type(precision).__name__,
                'fabric_precision_value':str(getattr(precision,'precision',None)),'parameter_dtypes':dtypes,
                'runtime_variant':execution['runtime_variant'],'implementation_sha256':file_sha(__file__),
                'optimization_helper_sha256':HELPER_SHA,'optimization_proof_sha256':proof['boundary_receipt_sha256']}
            for key in ('fabric_precision_class','fabric_precision_value','parameter_dtypes'):
                if runtime[key]!=expected_runtime[key]:raise ValueError('Capacity model precision/architecture differs: '+key)
            write_json(out/'resolved_runtime.json',runtime)
            initializer=network.token_initializer
            def inspect_features(module,inputs):
                f=inputs[0]
                execution['actual_transformed_atoms']=len(f['motif_pos'])
                execution['actual_fixed_sequence_atoms']=int(f['is_motif_atom_with_fixed_seq'].sum())
                execution['actual_fixed_coordinate_atoms']=int(f['is_motif_atom_with_fixed_coord'].sum())
                execution['actual_motif_positions_finite_zero']=bool(torch.isfinite(f['motif_pos']).all()) and not bool((f['motif_pos']!=0).any())
                if execution['actual_fixed_sequence_atoms'] or execution['actual_fixed_coordinate_atoms'] or not execution['actual_motif_positions_finite_zero']:
                    raise ValueError('Canonical all-free transformed motif features changed')
                write_json(out/'execution.json',execution)
            handles.append(initializer.register_forward_pre_hook(inspect_features))
            handles.extend(getattr(initializer,n).register_forward_hook(counter(n)) for n in counts)
            execution['optimization_guard_audit']=stack.enter_context(zero_mask_sinusoidal(initializer.motif_pos_embedder,args.source))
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
        for h in handles:h.remove()
        if initializer is not None:execution['instance_forward_restored']='forward' not in initializer.motif_pos_embedder.__dict__
        execution['elapsed_seconds']=time.monotonic()-started
        write_json(out/'execution.json',execution)
    designs=[]
    for path in sorted((out/'native').rglob('*.cif*')):
        design={'file':str(path.relative_to(out)),'sha256':file_sha(path)}
        try:design.update(extract_cif(path,{'protein':467,'rna':225}))
        except Exception as exc:design.update(valid_two_polymer_design=False,issues=['output_parse_error'],error=repr(exc))
        designs.append(design)
    valid=len(designs)==1 and designs[0].get('valid_two_polymer_design') is True
    write_json(out/'design_verification.json',{'attempted_samples':1,'output_structures':len(designs),'designs':designs,'all_expected_outputs_valid':valid})
    if len(designs)==1:
        design=designs[0];record.update(structure_path=str((out/design['file']).resolve()),structure_sha256=design['sha256'])
        for c in design.get('chains',[]):
            if c['polymer'] not in {'protein','rna'}:continue
            prefix='rt' if c['polymer']=='protein' else 'rna'
            record.update({prefix+'_sequence':c['sequence'],prefix+'_sha256':c['sequence_sha256'],c['polymer']+'_chain':c['chain'],c['polymer']+'_residue_offset':c['residue_offset']})
    record.update(valid=execution['exit_code']==0 and valid,execution_receipt_path=str((out/'execution.json').resolve()),
        execution_receipt_sha256=file_sha(out/'execution.json'),runtime_variant=execution['runtime_variant'],
        optimization_helper_sha256=HELPER_SHA,optimization_proof_sha256=proof['boundary_receipt_sha256'])
    if record['valid']:record['failure_reasons']=[]
    else:record['failure_reasons']=['native_execution_or_output_validation_failure']
    audit_sequence_lengths(record);write_json(out/'attempt.json',record)
    (out/'output_records.jsonl').write_text(json.dumps(record,sort_keys=True)+'\n')
    reservation.update(status='completed' if record['valid'] else 'failed_attempt_retained',execution_sha256=file_sha(out/'execution.json'))
    write_json(RESERVATION,reservation)
    if not record['valid']:raise RuntimeError('Capacity draw failed; exact planned attempt and all artifacts retained, no retry')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','checkpoint','checkpoint-receipt','prepared','preflight-receipt','planned','equivalence','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--equivalence-sha256',required=True);parser.add_argument('--threads',type=int,default=8)
    run(parser.parse_args())


if __name__=='__main__':main()
