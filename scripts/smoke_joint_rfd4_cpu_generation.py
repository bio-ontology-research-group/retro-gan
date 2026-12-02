#!/usr/bin/env python
"""One unchanged CPU development generation; not a matched benchmark or GPU resource test."""
from __future__ import annotations
import argparse
import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

from retro_gan.models.joint_diffusion import file_sha,fresh,write_json,extract_cif
from retro_gan.models.joint_rfd4 import verify_release,SCAFFOLD_SHA
from retro_gan.models.joint_rfd4_run import diagnostic_configs


def cpu_lightning_proxy(original,receipt):
    """Replace only generate.L's Trainer construction, never the global Lightning module."""
    def trainer(*args,**kwargs):
        if args or kwargs.get('accelerator')!='gpu' or kwargs.get('devices')!=1 or kwargs.get('num_nodes')!=1:
            raise ValueError('Unexpected native Trainer request; CPU smoke only accepts one GPU-to-CPU substitution')
        if kwargs.get('precision')!='32-true':raise ValueError('CPU generation requires explicit FP32')
        receipt['trainer_override']={'original_accelerator':'gpu','actual_accelerator':'cpu','devices':1,'num_nodes':1,'precision':'32-true'}
        return original.Trainer(**{**kwargs,'accelerator':'cpu'})
    return SimpleNamespace(seed_everything=original.seed_everything,Trainer=trainer)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','bundle','prepared','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--threads',type=int,default=8);args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in (None,'','-1'):raise ValueError('Development CPU smoke refuses a visible GPU allocation')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    import rfproteina
    import rfproteina.generate as generate
    from rfproteina.proteina import Proteina
    from hydra import compose,initialize_config_dir
    from retro_gan.models.joint_rfd4_invariance import assert_free_conditions
    release=verify_release(args.source,args.bundle)
    if not Path(rfproteina.__file__).resolve().is_relative_to(args.source.resolve()):raise ValueError('Imported model source mismatch')
    preflight=json.loads((args.prepared/'receipt.json').read_text())
    if (preflight.get('status')!='passed' or preflight.get('release')!=release
        or preflight.get('expected_polymers')!={'protein':80,'rna':38}
        or preflight.get('scaffold_source_sha256')!=SCAFFOLD_SHA
        or preflight.get('input_sha256')!=file_sha(args.prepared/'input.cif')):
        raise ValueError('Only the verified exposed 80-aa/38-nt development input is allowed')
    invariance=preflight.get('invariance_audit',{}).get('encoder_invariance',{})
    if set(invariance)!={'conditioning','sequence_representation','pair_representation'} or any(not r.get('exactly_equal') or r.get('max_absolute_difference')!=0 for r in invariance.values()):
        raise ValueError('Exact native hidden-input encoder invariance is required')
    if torch.cuda.is_available():raise ValueError('No GPU may be visible')
    torch.set_num_threads(args.threads);out=fresh(args.output);started=time.monotonic()
    overrides=['inference_experiment=quickstart',f'inputs={args.prepared.resolve()/"input.cif"}',
        f'out_dir={out.resolve()/"native"}',f'hf_ckpt_path={args.bundle.resolve()}','hf_ckpt_revision=null',
        'inference_backend=native','precision=32-true','compile_lengths=null','adapter_path=null',
        'num_replicates=1','batch_size=1','num_workers=0','seed=17',
        'recycle_strategy=thinking_medium','generation.args.nsteps=60','generation.args.guidance_w=1.0',
        'generation.args.partial_t_backbone=null','generation.args.partial_t_latent=null',
        'generation.args.partial_trajectory_fraction_steps=null','generation.args.inverse_folding=false',
        'prevalidate_inputs=true','skip_existing=false','compress_outputs=false','metrics_tags=[]',
        'delete_failing_pre_oracle=false']
    write_json(out/'native_overrides.json',overrides)
    execution={'status':'started','scope':'Unchanged CPU development feasibility only; not retron adaptation, matched benchmark, BF16 validation, or GPU utilization evidence',
        'production_eligible':False,'adapted':False,'adapter_selection_allowed':False,
        'release':release,'expected_polymers':{'protein':80,'rna':38},'samples':1,'seed':17,
        'prepared_receipt_sha256':file_sha(args.prepared/'receipt.json'),'input_sha256':preflight['input_sha256'],
        'runtime_only_cpu_overrides':{'trainer_accelerator':'cpu','precision':'32-true','attention_type':'torch','tri_mult_backend':'torch','num_workers':0,'threads':args.threads},
        'source_files':{str(path):file_sha(path) for path in [Path(generate.__file__),args.source/'src/rfproteina/flow_matching/product_space_flow_matcher.py']},
        'implementation_sha256':file_sha(Path(__file__)),
        'software':{name:importlib.metadata.version(name) for name in ['torch','atomworks','lightning','hydra-core','omegaconf']}}
    runtime={'native_full_noise_entry_observed':False,'partial_entry_observed':False}
    write_json(out/'execution.json',execution)
    write_json(out/'design_verification.json',{'attempted_samples':1,'output_structures':0,'designs':[],'all_expected_outputs_valid':False,'status':'not_completed'})
    original_lightning=generate.L;original_profile=sys.getprofile();error=None
    try:
        with (out/'native.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            try:
                with initialize_config_dir(config_dir=str(args.source.resolve()/'configs'),version_base='1.3'):
                    cfg=compose(config_name='inference',overrides=overrides)
                if cfg.get('adapter_path') is not None or any(cfg.nn.values()):raise ValueError('Adapters and mutable inference NN overrides are forbidden')
                if cfg.generation.args.inverse_folding or any(cfg.generation.args.get(k) is not None for k in ['partial_t_backbone','partial_t_latent','partial_trajectory_fraction_steps']):
                    raise ValueError('Only native full-noise generation is allowed')
                model=Proteina.from_pretrained(args.bundle,local_files_only=True,device='cpu',nn_overrides={'attention_type':'torch','tri_mult_backend':'torch'})
                if getattr(model.nn,'peft_config',None):raise ValueError('Development test adapters must not enter generation')
                runtime.update(diagnostic_configs(cfg,model.cfg_exp))
                write_json(out/'resolved_runtime.json',runtime)
                full_code=model.fm.full_simulation.__func__.__code__
                partial_code=model.fm.partial_simulation.__func__.__code__

                def observe_entry(frame,event,arg):
                    # Read-only call observation: neither model nor sampling methods are replaced.
                    if event!='call':return
                    if frame.f_code is partial_code:
                        runtime['partial_entry_observed']=True
                        raise ValueError('Unexpected partial-noise trajectory')
                    if frame.f_code is not full_code:return
                    values=frame.f_locals;batch=values['batch']
                    if values['nsteps']!=60 or values['nsamples']!=1 or values['n']!=118 or sum(values['recycle_depths'])!=180:
                        raise ValueError('Native sampling budget or token count differs from the fixed pilot')
                    if str(values['device'])!='cpu':raise ValueError('Native sampler unexpectedly selected another device')
                    audits=[assert_free_conditions(atoms) for atoms in batch['atom_array_batch']]
                    if batch.get('coord_cond_mask') is not None and batch['coord_cond_mask'].any():raise ValueError('Coordinates became conditioned')
                    runtime.update(native_full_noise_entry_observed=True,actual_steps=values['nsteps'],actual_trunk_passes=sum(values['recycle_depths']),
                        actual_recycle_depths=list(values['recycle_depths']),actual_condition_audits=audits,
                        initialization='Observed entry into unchanged native full_simulation, which initializes with sample_noise; no partial or inverse-folding configuration')
                    write_json(out/'resolved_runtime.json',runtime)
                    sys.setprofile(original_profile)

                generate.L=cpu_lightning_proxy(original_lightning,runtime)
                sys.setprofile(observe_entry)
                generate.run_generation(cfg,model=model)
                if not runtime['native_full_noise_entry_observed']:raise ValueError('No genuine native full-noise generation was observed')
            except BaseException:
                traceback.print_exc(file=log)
                raise
    except BaseException as caught:
        error=caught
        execution['failure']=f'{type(caught).__name__}: {caught}'
    finally:
        sys.setprofile(original_profile);generate.L=original_lightning
        execution.update(status='failed' if error else 'native_completed',elapsed_seconds=time.monotonic()-started,
            module_local_lightning_binding_restored=generate.L is original_lightning)
        write_json(out/'execution.json',execution);write_json(out/'resolved_runtime.json',runtime)
    designs=[]
    for path in sorted((out/'native').rglob('*_generated.cif')):
        record={'file':str(path.relative_to(out)),'sha256':file_sha(path)}
        try:record.update(extract_cif(path,{'protein':80,'rna':38}))
        except Exception as caught:record.update(valid_two_polymer_design=False,issues=['output_parse_error'],parse_error=f'{type(caught).__name__}: {caught}')
        designs.append(record)
    valid=error is None and len(designs)==1 and designs[0].get('valid_two_polymer_design') is True
    write_json(out/'design_verification.json',{'attempted_samples':1,'output_structures':len(designs),'designs':designs,'all_expected_outputs_valid':valid})
    write_json(out/'artifact_hashes.json',{str(path.relative_to(out)):file_sha(path) for path in out.rglob('*') if path.is_file()})
    if error is not None:raise RuntimeError('Native CPU development generation failed; raw failure and denominator retained') from error
    if not valid:raise ValueError('Native CPU output verification failed; all artifacts retained')
    print(json.dumps({'status':'passed','scope':execution['scope'],'output':str(out),'elapsed_seconds':execution['elapsed_seconds']}),flush=True)

if __name__=='__main__':main()
