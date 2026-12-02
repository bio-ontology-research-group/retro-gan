"""Native unchanged RFD4 inference after the independent CPU input gate."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

from .joint_diffusion import file_sha, fresh, write_json, extract_cif
from .joint_rfd4 import verify_release


def consume_loaded_model_overrides(cfg):
    requested={key:value for key,value in cfg['nn'].items() if value is not None}
    if requested!={'attention_type':'torch'}:
        raise ValueError('Only the reviewed explicit load-time attention override is supported')
    for key in cfg['nn']:cfg['nn'][key]=None
    return requested


def diagnostic_configs(cfg, model_cfg):
    """Mirror the pinned native HF diagnostic view; retain all original expressions."""
    from omegaconf import OmegaConf
    excluded={'ckpt_path','ckpt_name','autoencoder_ckpt_path'} if cfg.get('hf_ckpt_path') else set()
    effective=OmegaConf.masked_copy(cfg,[key for key in cfg if key not in excluded])
    unresolved=OmegaConf.to_container(cfg,resolve=False)
    return {'unresolved_inference_config':unresolved,
        'unused_legacy_checkpoint_fields':{key:unresolved[key] for key in sorted(excluded) if key in unresolved},
        'checkpoint_resolution_policy':'Pinned native generate.main_hydra HF-bundle diagnostic exclusions; embedded model and AE loaded from verified local bundle',
        'resolved_inference_config':OmegaConf.to_container(effective,resolve=True),
        'loaded_model_config':OmegaConf.to_container(model_cfg,resolve=True)}


def native(args):
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from rfproteina.proteina import Proteina
    from rfproteina.generate import run_generation
    from .joint_rfd4_invariance import assert_free_conditions
    overrides=json.loads(args.overrides.read_text())
    with initialize_config_dir(config_dir=str(args.source.resolve()/'configs'),version_base='1.3'):
        cfg=compose(config_name='inference',overrides=overrides)
    if cfg.generation.args.inverse_folding or any(cfg.generation.args.get(k) is not None for k in ['partial_t_backbone','partial_t_latent','partial_trajectory_fraction_steps']):
        raise ValueError('Unconditional baseline must start from native full noise')
    model=Proteina.from_pretrained(cfg.hf_ckpt_path,local_files_only=True,device='cpu',nn_overrides={'attention_type':'torch'})
    load_time_overrides=consume_loaded_model_overrides(cfg)
    runtime={'load_time_nn_overrides':load_time_overrides,**diagnostic_configs(cfg,model.cfg_exp),
             'full_simulation_calls':0,'partial_simulation_calls':0,
             'parameter_dtypes':sorted({str(p.dtype) for p in model.parameters()})}
    original_full=model.fm.full_simulation
    def checked_full(*pargs,**kwargs):
        batch=kwargs['batch']
        masks=[assert_free_conditions(atoms) for atoms in batch['atom_array_batch']]
        if batch.get('coord_cond_mask') is not None and batch['coord_cond_mask'].any():
            raise ValueError('Conditioned coordinates appeared at native full-noise initialization')
        runtime['full_simulation_calls']+=1
        if cfg.get('adapter_path'):
            from peft import get_peft_model_state_dict
            from .joint_rfd4_training import tensor_hash
            if not getattr(model.nn,'peft_config',None):raise ValueError('Requested trained adapter was not loaded by native inference')
            runtime['actual_loaded_adapter_state_sha256']=tensor_hash(get_peft_model_state_dict(model.nn).items())
            runtime['actual_loaded_adapter_file_sha256']=file_sha(Path(cfg.adapter_path)/'adapter_model.safetensors')
        runtime['actual_batch_condition_audits']=masks
        runtime['initialization']='native full_simulation -> sample_noise; clean encoded template is not the initial state'
        write_json(args.runtime_output,runtime)
        return original_full(*pargs,**kwargs)
    def reject_partial(*pargs,**kwargs):
        raise ValueError('Partial simulation is prohibited in the unconditional baseline')
    model.fm.full_simulation=checked_full
    model.fm.partial_simulation=reject_partial
    write_json(args.runtime_output,runtime)
    torch.cuda.reset_peak_memory_stats()
    run_generation(cfg,model=model)
    runtime['cuda_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    runtime['cuda_peak_reserved_bytes']=torch.cuda.max_memory_reserved()
    write_json(args.runtime_output,runtime)


def run(args):
    import torch
    import rfproteina
    release=verify_release(args.source,args.bundle)
    if not Path(rfproteina.__file__).resolve().is_relative_to(args.source.resolve()):raise ValueError('Imported RFD4 source mismatch')
    receipt=json.loads((args.prepared/'receipt.json').read_text())
    if receipt.get('status')!='passed' or receipt.get('release')!=release or file_sha(args.prepared/'input.cif')!=receipt.get('input_sha256'):
        raise ValueError('CPU preflight does not match current input/release')
    if set(receipt.get('invariance_audit',{}).get('encoder_invariance',{}))!={'conditioning','sequence_representation','pair_representation'}:
        raise ValueError('CPU native condition-encoding invariance gate is required')
    for audit in receipt['invariance_audit']['encoder_invariance'].values():
        if not audit.get('exactly_equal') or audit.get('max_absolute_difference')!=0:raise ValueError('Placeholder information leakage')
    monomer=getattr(args,'mode','joint')!='joint'
    expected=receipt['expected_polymers']
    if monomer:
        polymer={'protein_only':'protein','rna_only':'rna'}[args.mode]
        if set(expected)!={polymer}:raise ValueError('Monomer mode/input polymer mismatch')
    elif set(expected)!={'protein','rna'}:raise ValueError('Joint mode requires both polymers')
    adapter_binding=None
    if getattr(args,'selection',None):
        from .joint_rfd4_selection import verify_selected_adapter
        if not args.training_prepared:raise ValueError('Original training preparation required for adapted inference')
        adapter_binding=verify_selected_adapter(args.selection,args.training_prepared,release,training_receipt=args.training_receipt,adapter=args.adapter)
    elif any(getattr(args,k,None) is not None for k in ['training_prepared','training_receipt','adapter']):
        raise ValueError('Adapter paths cannot bypass validation-only selection')
    if type(args.samples) is not int or args.samples<1:raise ValueError('Positive sample count required')
    if torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated GPU required')
    out=fresh(args.output)
    overrides=['inference_experiment=quickstart',f'inputs={args.prepared.resolve()/"input.cif"}',
        f'out_dir={out.resolve()/"native"}',f'hf_ckpt_path={args.bundle.resolve()}','hf_ckpt_revision=null',
        'inference_backend=native','precision=bf16-mixed','compile_lengths=null','nn.attention_type=torch',
        f'num_replicates={args.samples}','batch_size=1','num_workers=2',f'seed={args.seed}',
        'recycle_strategy=thinking_medium','generation.args.nsteps=60','generation.args.guidance_w=1.0',
        'generation.args.partial_t_backbone=null','generation.args.partial_t_latent=null',
        'generation.args.partial_trajectory_fraction_steps=null','generation.args.inverse_folding=false',
        'prevalidate_inputs=true','skip_existing=false','compress_outputs=false','metrics_tags=[]',
        'delete_failing_pre_oracle=false']
    if adapter_binding:overrides.append(f' adapter_path={adapter_binding["adapter_path"]}'.strip())
    write_json(out/'native_overrides.json',overrides)
    command=[sys.executable,'-m','retro_gan.models.joint_rfd4_run','_native','--source',str(args.source.resolve()),
        '--overrides',str(out.resolve()/'native_overrides.json'),'--runtime-output',str(out.resolve()/'resolved_runtime.json')]
    execution={'task':'validation_selected_retron_joint_adapter' if adapter_binding else 'unchanged_joint_foundation_baseline','adapted':bool(adapter_binding),'adapter_binding':adapter_binding,'release':release,
        'prepared_receipt_sha256':file_sha(args.prepared/'receipt.json'),'input_sha256':receipt['input_sha256'],
        'mode':getattr(args,'mode','joint'),'expected_polymers':receipt['expected_polymers'],'seed':args.seed,'samples':args.samples,
        'started_utc':datetime.now(timezone.utc).isoformat(),'command':command,
        'gpu':torch.cuda.get_device_properties(0).name,'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory,
        'software':{name:importlib.metadata.version(name) for name in ['torch','atomworks','peft']},
        'implementation_sha256':file_sha(Path(__file__))}
    write_json(out/'execution.json',execution);started=time.monotonic()
    with (out/'native.log').open('w') as log:
        result=subprocess.run(command,cwd=args.source,stdout=log,stderr=subprocess.STDOUT)
    execution.update(exit_code=result.returncode,elapsed_seconds=time.monotonic()-started)
    write_json(out/'execution.json',execution)
    paths=sorted((out/'native').rglob('*_generated.cif'))
    designs=[]
    for path in paths:
        record={'file':str(path.relative_to(out)),'sha256':file_sha(path)}
        try:record.update(extract_cif(path,receipt['expected_polymers'],monomer=monomer))
        except Exception as error:record.update(valid_two_polymer_design=False,issues=['output_parse_error'],parse_error=f'{type(error).__name__}: {error}')
        designs.append(record)
    verification={'attempted_samples':args.samples,'output_structures':len(designs),'designs':designs,
        'all_expected_outputs_valid':len(designs)==args.samples and all(x.get('valid_single_polymer_design' if monomer else 'valid_two_polymer_design',False) for x in designs)}
    write_json(out/'design_verification.json',verification)
    write_json(out/'artifact_hashes.json',{str(p.relative_to(out)):file_sha(p) for p in out.rglob('*') if p.is_file()})
    if result.returncode:raise RuntimeError('Native RFD4 failed; raw log, attempted denominator and outputs retained')
    if adapter_binding:
        runtime=json.loads((out/'resolved_runtime.json').read_text())
        if runtime.get('actual_loaded_adapter_state_sha256')!=adapter_binding['adapter_state_sha256'] or runtime.get('actual_loaded_adapter_file_sha256')!=adapter_binding['adapter_file_sha256']:
            raise ValueError('Native inference loaded adapter does not match selected training tensors')
    if not verification['all_expected_outputs_valid']:raise ValueError('Joint design output verification failed; outputs retained')
    print(json.dumps(verification),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('run')
    for field in ['source','bundle','prepared','output']:q.add_argument('--'+field,type=Path,required=True)
    q.add_argument('--seed',type=int,default=17);q.add_argument('--samples',type=int,default=1)
    q.add_argument('--mode',choices=['joint','protein_only','rna_only'],default='joint')
    for field in ['selection','training-prepared','training-receipt','adapter']:q.add_argument('--'+field,type=Path)
    q.set_defaults(func=run)
    q=sub.add_parser('_native',help=argparse.SUPPRESS)
    for field in ['source','overrides','runtime-output']:q.add_argument('--'+field,type=Path,required=True)
    q.set_defaults(func=native)
    args=p.parse_args();args.func(args)

if __name__=='__main__':main()
