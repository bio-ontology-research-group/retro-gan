#!/usr/bin/env python3
"""CPU software validation of the real checkpoint's unchanged dense initializer.

No sampler, optimizer, scientific design or production setting is executed.
The native pipeline and official checkpoint loader supply the actual features
and EMA inference weights; only one motif-distance instance is temporarily patched.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

from retro_gan.models.joint_diffusion import file_sha,fresh,write_json,verify_source,verify_checkpoint,validate_case
from retro_gan.models.rfd3_zero_mask import zero_mask_sinusoidal,BLOCKS_SHA256,ENCODERS_SHA256


def state_sha(module):
    digest=hashlib.sha256()
    for name,value in sorted(module.state_dict().items()):
        value=value.detach().cpu().contiguous()
        digest.update(name.encode());digest.update(str(value.dtype).encode());digest.update(str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(__import__('torch').uint8).numpy().tobytes())
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','checkpoint','checkpoint-receipt','prepared','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--threads',type=int,default=8)
    args=parser.parse_args();out=fresh(args.output);started=time.monotonic()
    report={'status':'started','scope':'CPU initializer-equivalence software validation only; no full sampling or capacity claim',
            'implementation_sha256':file_sha(__file__),'helper_sha256':file_sha(Path(__file__).parents[1]/'src/retro_gan/models/rfd3_zero_mask.py'),
            'sampler_calls':0,'optimizer_steps':0,'saved_models':False,'low_memory_mode':False,
            'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
    write_json(out/'receipt.json',report)
    try:
        import torch
        from rfd3na.engine import RFD3InferenceEngine,RFD3InferenceConfig
        from rfd3na.inference.datasets import ContigJsonDataset
        from rfd3na._core.training.EMA import EMA
        from rfd3na.model.RFD3 import RFD3
        from rfd3na.model.layers.encoders import TokenInitializer
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or torch.cuda.is_available():
            raise ValueError('This reviewed harness is CPU-only; hide all GPUs')
        if os.environ.get('RFD3_LOW_MEMORY_MODE') not in (None,'0'):
            raise ValueError('Official low-memory mode would change the learned initializer')
        torch.set_num_threads(args.threads)
        report['source']=verify_source(args.source)
        report['checkpoint']=verify_checkpoint(args.checkpoint,args.checkpoint_receipt)
        case=json.loads((args.prepared/'case.json').read_text());validate_case(case)
        manifest=json.loads((args.prepared/'manifest.json').read_text())
        if case['expected_polymers']!={'protein':80,'rna':40}:raise ValueError('Only the existing80aa/40nt development case is approved')
        if (file_sha(args.prepared/'case.json')!=manifest['case_sha256']
                or file_sha(args.prepared/'input.json')!=manifest['input_sha256']):raise ValueError('Prepared native input changed')
        report['prepared_manifest']=manifest
        engine=RFD3InferenceEngine(**RFD3InferenceConfig(ckpt_path=args.checkpoint,seed=17,
            diffusion_batch_size=1,skip_existing=False,read_sequence_from_sequence_head=False,
            low_memory_mode=False,inference_sampler={'num_timesteps':200}))
        # Official BaseInferenceEngine override API, confined to this CPU harness.
        engine._assign_override('trainer.accelerator','cpu')
        engine._assign_override('trainer.precision','32-true')
        engine._assign_override('trainer.strategy','auto')
        engine.initialize()
        dataset=ContigJsonDataset(data=str((args.prepared/'input.json').resolve()),
            cif_parser_args=None,transform=engine.pipeline,name='zero-mask-software-validation',
            subset_to_keys=None,eval_every_n=1)
        if len(dataset)!=1:raise ValueError('Expected one exact development input')
        batch=dataset[0];features=batch['feats']
        network=engine.trainer.state['model']
        if hasattr(network,'module'):network=network.module
        ema=isinstance(network,EMA)
        if ema:
            if network.training:raise ValueError('EMA must use official evaluation shadow weights')
            network=network.shadow
        if type(network) is not RFD3 or network.training:raise ValueError('Unexpected official inference model/evaluation state')
        initializer=network.token_initializer
        if type(initializer) is not TokenInitializer or initializer.use_chunked_pll:
            raise ValueError('Dense native TokenInitializer required')
        report['actual_ema_shadow_used']=ema;report['torch_version']=torch.__version__
        report['fabric_precision_class']=type(engine.trainer.fabric._precision).__name__
        report['parameter_dtypes']=sorted({str(p.dtype) for p in initializer.parameters()})
        motif=initializer.motif_pos_embedder
        for name in ('is_motif_atom_with_fixed_seq','is_motif_atom_with_fixed_coord'):
            if bool(features[name].any()):raise ValueError('Actual native feature has a visible motif condition')
        if not bool(torch.isfinite(features['motif_pos']).all()) or bool((features['motif_pos']!=0).any()):
            raise ValueError('Actual unconditional native motif coordinates are not exactly finite zeros')
        # The built input also rules out unindexed motifs and retained fixture atoms.
        atoms=batch['atom_array']
        annotations=atoms.get_annotation_categories()
        motif_flags={name:int(atoms.get_annotation(name).sum()) for name in annotations if name.startswith('is_motif')}
        if any(motif_flags.values()):raise ValueError('Native parsed array retains motif/unindexed context')
        report['actual_feature_audit']={'atom_count':len(features['motif_pos']),
            'motif_positions_finite_exact_zero':True,'motif_annotation_counts':motif_flags,
            'fixed_sequence_atoms':int(features['is_motif_atom_with_fixed_seq'].sum()),
            'fixed_coordinate_atoms':int(features['is_motif_atom_with_fixed_coord'].sum())}
        before=state_sha(network);report['model_state_sha256_before']=before
        report['precision_comparisons']=[]
        for precision in ('fp32','bf16-autocast'):
            calls={'process_pll':0,'project_pll':0}
            def hook(name):
                def observe(*unused):calls[name]+=1
                return observe
            handles=[getattr(initializer,n).register_forward_hook(hook(n)) for n in calls]
            try:
                with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16,enabled=precision=='bf16-autocast'):
                    rng=torch.get_rng_state().clone()
                    original=initializer(copy.deepcopy(features))
                    original_calls=dict(calls)
                    if not torch.equal(rng,torch.get_rng_state()):raise ValueError('Original initializer unexpectedly consumed RNG')
                    with zero_mask_sinusoidal(motif,args.source) as stats:
                        optimized=initializer(copy.deepcopy(features))
                    if not torch.equal(rng,torch.get_rng_state()):raise ValueError('Shortcut changed RNG state')
                if set(original)!=set(optimized):raise ValueError('Initializer output keys changed')
                comparisons={}
                for name,value in original.items():
                    other=optimized[name]
                    if (value.dtype!=other.dtype or value.shape!=other.shape
                            or not bool(torch.isfinite(value).all()) or not torch.equal(value,other)):
                        raise ValueError('Native initializer output differs: '+precision+'/'+name)
                    comparisons[name]={'dtype':str(value.dtype),'shape':list(value.shape),'exactly_equal':True,'max_absolute_difference':0.0}
                if original_calls!={'process_pll':1,'project_pll':1} or calls!={'process_pll':2,'project_pll':2}:
                    raise ValueError('Dense learned downstream processing was skipped')
                if stats['fast_calls']!=1 or stats['fallback_calls']!=0:raise ValueError('Actual checkpoint motif call did not use guarded shortcut')
                if 'forward' in motif.__dict__:raise ValueError('Normal-exit instance restoration failed')
                report['precision_comparisons'].append({'precision':precision,'outputs':comparisons,'shortcut':stats,
                    'original_downstream_calls':original_calls,'both_passes_downstream_calls':dict(calls),'torch_RNG_unchanged':True})
            finally:
                for handle in handles:handle.remove()
        try:
            with zero_mask_sinusoidal(motif,args.source):raise RuntimeError('deliberate restoration check')
        except RuntimeError as exc:
            if str(exc)!='deliberate restoration check':raise
        if 'forward' in motif.__dict__:raise ValueError('Exceptional-exit instance restoration failed')
        motif.forward=motif.forward
        try:
            try:
                with zero_mask_sinusoidal(motif,args.source):pass
            except ValueError:report['preexisting_forward_override_rejected']=True
            else:raise ValueError('Existing instance forward override was not rejected')
        finally:del motif.forward
        after=state_sha(network)
        if before!=after:raise ValueError('Inference altered actual checkpoint tensors')
        report.update(status='passed',model_state_sha256_after=after,model_weights_unchanged=True,
            normal_and_exception_restoration_verified=True,
            unchanged_source_after=verify_source(args.source),blocks_sha256=BLOCKS_SHA256,encoders_sha256=ENCODERS_SHA256)
    except Exception as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['elapsed_seconds']=time.monotonic()-started;write_json(out/'receipt.json',report)


if __name__=='__main__':main()
