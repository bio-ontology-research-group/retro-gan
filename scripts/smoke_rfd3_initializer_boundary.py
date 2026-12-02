#!/usr/bin/env python3
"""Prospective exact initializer proof; stop before any native denoising.

Historical whole-sampler proofs and production settings are never modified.
"""
import argparse
import copy
from contextlib import nullcontext
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import random
import time

from retro_gan.models.joint_diffusion import file_sha, fresh, write_json, verify_source, verify_checkpoint
from retro_gan.models.rfd3_zero_mask import zero_mask_sinusoidal
from smoke_rfd3_zero_mask import state_sha
from smoke_rfd3_zero_mask_gpu import tensor_record, rng_record, validate_inputs

ORDER = ('original_a', 'original_b', 'shortcut')
NATIVE_RESHAPE = {'feature':'ref_atom_name_chars', 'before_shape':[2040,4,64],
                  'after_shape':[2040,256], 'before_stride':[256,64,1], 'after_stride':[256,1]}


class BoundaryComplete(BaseException):
    """Intentional stop outside ordinary per-design error handlers, before sampler."""


def capture_rng():
    import numpy as np
    import torch
    return (random.getstate(), np.random.get_state(), torch.get_rng_state().clone(),
            [s.clone() for s in torch.cuda.get_rng_state_all()])


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state[0]); np.random.set_state(state[1])
    torch.set_rng_state(state[2]); torch.cuda.set_rng_state_all(state[3])


def tree_record(value):
    """Record every feature/output, including tensor layout and opaque metadata."""
    import torch
    if isinstance(value, torch.Tensor):
        return {'kind': 'tensor', **tensor_record(value), 'stride': list(value.stride()),
                'storage_offset': value.storage_offset(), 'layout': str(value.layout),
                'device': str(value.device), 'requires_grad': value.requires_grad}
    if isinstance(value, dict):
        return {'kind': 'dict', 'items': [(str(k), tree_record(v)) for k, v in value.items()]}
    if isinstance(value, (list, tuple)):
        return {'kind': type(value).__name__, 'items': [tree_record(v) for v in value]}
    return {'kind': type(value).__module__+'.'+type(value).__qualname__,
            'sha256': hashlib.sha256(pickle.dumps(value)).hexdigest()}


def assert_native_poststate(before, after):
    """Only the pinned native dictionary-view reshape is allowed; bytes stay exact."""
    if before.get('kind')!='dict' or after.get('kind')!='dict':
        raise ValueError('Complete native feature dictionary records required')
    expected=copy.deepcopy(before)
    matches=[item for item in expected['items'] if item[0]==NATIVE_RESHAPE['feature']]
    if len(matches)!=1: raise ValueError('Native atom-name feature missing or duplicated')
    tensor=matches[0][1]
    if (tensor.get('kind')!='tensor' or tensor.get('dtype')!='torch.bfloat16'
            or tensor.get('shape')!=NATIVE_RESHAPE['before_shape']
            or tensor.get('stride')!=NATIVE_RESHAPE['before_stride']):
        raise ValueError('Unexpected original native atom-name feature layout')
    tensor['shape']=NATIVE_RESHAPE['after_shape'];tensor['stride']=NATIVE_RESHAPE['after_stride']
    if expected!=after: raise ValueError('Input change exceeds documented native reshape')


def independent_features(features):
    """Deep-copy the entire actual feature tree, retaining native tensor layouts."""
    return copy.deepcopy(features)


def assert_independent_storage(source, copied):
    import torch
    def storages(value):
        if isinstance(value,torch.Tensor):
            return {(str(value.device),value.untyped_storage().data_ptr())} if value.numel() else set()
        if isinstance(value,dict): return set().union(*(storages(v) for v in value.values()))
        if isinstance(value,(list,tuple)): return set().union(*(storages(v) for v in value))
        return set()
    if source is copied or storages(source)&storages(copied):
        raise ValueError('Branch feature copy shares tensor storage with original')


def assert_equivalent(branches):
    if tuple(b['variant'] for b in branches) != ORDER:
        raise ValueError('Three prescribed branches required in fixed order')
    first = branches[0]
    for b in branches:
        for key in ('input_before', 'input_after', 'source_input_before', 'source_input_after', 'output', 'rng_before', 'model_before'):
            if b[key] != first[key]:
                raise ValueError(f'Exact branch mismatch: {b["variant"]}/{key}')
        if b['input_before']!=b['source_input_before'] or b['source_input_before']!=b['source_input_after']:
            raise ValueError('Independent branch input or original feature tree changed')
        if b.get('tensor_storage_disjoint') is not True: raise ValueError('Missing independent tensor-storage check')
        assert_native_poststate(b['input_before'],b['input_after'])
        for before, after in (('rng_before','rng_after'), ('model_before','model_after')):
            if b[before] != b[after]:
                raise ValueError(f'State changed: {b["variant"]}/{before}')
        if b['dense_calls'] != {'process_pll': 1, 'project_pll': 1}:
            raise ValueError('Learned dense correction must execute exactly once per branch')
        if not b['motif_override_restored']:
            raise ValueError('Motif instance override not restored')
        if b['variant'] == 'shortcut':
            if b['shortcut']['fast_calls'] != 1 or b['shortcut']['fallback_calls'] != 0:
                raise ValueError('Shortcut must execute once without fallback')
        elif b['shortcut'] is not None:
            raise ValueError('Original control must not install the shortcut')


def validate_protocol(protocol, helper_sha):
    expected={'protocol':'initializer-boundary-v2', 'branch_order':list(ORDER),
              'development_lengths':{'protein':80,'rna':40}, 'actual_feature_dtype':'torch.bfloat16',
              'native_precision':'bf16-mixed', 'seed':17, 'configured_steps':200,
              'executed_denoiser_calls':0, 'samples_generated':0, 'low_memory_mode':False,
              'source_revision':'1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb',
              'checkpoint_sha256':'e8802fbc008cb4cf5a9a04985a331fb068288bdd9a5fcc6deb0861b09699039a',
              'helper_sha256':helper_sha,'independent_feature_copies':True,'permitted_native_input_change':NATIVE_RESHAPE}
    for key,value in expected.items():
        if protocol.get(key)!=value: raise ValueError('Prospective protocol mismatch: '+key)


def bind_verified_identity(protocol, source, checkpoint):
    if source.get('commit')!=protocol['source_revision']:
        raise ValueError('Actual source differs from prospective protocol')
    if checkpoint.get('sha256')!=protocol['checkpoint_sha256']:
        raise ValueError('Actual checkpoint differs from prospective protocol')


def run(args):
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from rfd3na.engine import RFD3InferenceEngine, RFD3InferenceConfig
    from rfd3na._core.training.EMA import EMA
    from rfd3na.model.RFD3 import RFD3
    from rfd3na.model.layers.encoders import TokenInitializer
    out = fresh(args.output); started = time.monotonic(); network = None; initializer = None
    handles = []; entered = 0; counts = {'process_pll': 0, 'project_pll': 0}
    report = {'status': 'started', 'protocol': 'initializer-boundary-v2', 'branches': [],
              'scope': 'Exact changed-computation proof only; no full sampler or capacity claim',
              'implementation_sha256': file_sha(__file__), 'seed': 17, 'configured_steps': 200,
              'executed_denoiser_calls': 0, 'samples_generated': 0, 'low_memory_mode': False,
              'slurm_job_id': os.environ.get('SLURM_JOB_ID')}
    write_json(out/'receipt.json', report)
    try:
        if os.environ.get('RFD3_LOW_MEMORY_MODE') not in (None, '0'):
            raise ValueError('Default learned dense computation required')
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise ValueError('One BF16-capable GPU required')
        torch.set_num_threads(args.threads)
        import retro_gan.models.rfd3_zero_mask as helper
        protocol=json.loads(args.protocol.read_text())
        validate_protocol(protocol,file_sha(helper.__file__))
        report.update(protocol_sha256=file_sha(args.protocol),protocol_content=protocol)
        report.update(source=verify_source(args.source), checkpoint=verify_checkpoint(args.checkpoint,args.checkpoint_receipt),
                      prepared_manifest=validate_inputs(args), helper_sha256=file_sha(helper.__file__),
                      torch_version=torch.__version__, gpu=torch.cuda.get_device_properties(0).name)
        bind_verified_identity(protocol,report['source'],report['checkpoint'])
        native_root=args.source.resolve()/'models/rfd3na/src/rfd3na'
        expected_types={RFD3:native_root/'model/RFD3.py',TokenInitializer:native_root/'model/layers/encoders.py'}
        for cls,path in expected_types.items():
            if Path(inspect.getsourcefile(cls)).resolve()!=path:
                raise ValueError('Imported native implementation is outside pinned source')
        report['imported_native_modules']={cls.__name__:{'path':str(path),'sha256':file_sha(path)} for cls,path in expected_types.items()}
        overrides=[f'inputs={args.prepared.resolve()/"input.json"}',f'out_dir={out.resolve()/"native"}',
                   f'ckpt_path={args.checkpoint.resolve()}','seed=17','diffusion_batch_size=1','n_batches=1',
                   'inference_sampler.num_timesteps=200','read_sequence_from_sequence_head=False',
                   'prevalidate_inputs=True','skip_existing=False','dump_trajectories=False',
                   'output_full_json=True','low_memory_mode=False']
        with initialize_config_dir(config_dir=str(args.source.resolve()/'models/rfd3na/configs'),version_base='1.3'):
            cfg=OmegaConf.to_container(compose(config_name='inference',overrides=overrides),resolve=True)
        report['resolved_inference_config']=cfg
        run_keys={'inputs','n_batches','out_dir'}
        engine=RFD3InferenceEngine(**RFD3InferenceConfig(**{k:v for k,v in cfg.items() if k not in run_keys|{'_target_'}}))
        initialize=engine.initialize
        def initialized():
            nonlocal network, initializer
            actual=initialize()
            if network is not None: return actual
            network=engine.trainer.state['model']
            if hasattr(network,'module'): network=network.module
            if not isinstance(network,EMA) or network.training: raise ValueError('Actual native EMA required')
            network=network.shadow; initializer=network.token_initializer
            if type(network) is not RFD3 or type(initializer) is not TokenInitializer or network.training or initializer.use_chunked_pll:
                raise ValueError('Pinned eval-mode dense RFD3 required')
            precision=engine.trainer.fabric._precision
            report['fabric_precision']=str(getattr(precision,'precision',None))
            if report['fabric_precision']!='bf16-mixed': raise ValueError('Native BF16 mixed precision required')
            if 'forward' in initializer.__dict__: raise ValueError('Prior initializer override forbidden')
            original=initializer.forward
            for name in counts:
                def counted(*unused, name=name): counts[name]+=1
                handles.append(getattr(initializer,name).register_forward_hook(counted))
            def forbid_denoising(*unused):
                report['executed_denoiser_calls']+=1
                raise RuntimeError('Initializer-only diagnostic reached denoiser')
            handles.append(network.diffusion_module.register_forward_pre_hook(forbid_denoising))
            def boundary(features):
                nonlocal entered
                entered+=1
                if entered!=1 or torch.is_grad_enabled(): raise ValueError('One native inference boundary required')
                if not torch.is_autocast_enabled('cuda') or torch.get_autocast_dtype('cuda')!=torch.bfloat16:
                    raise ValueError('Actual CUDA BF16 autocast required')
                if features['motif_pos'].dtype!=torch.bfloat16:
                    raise ValueError('Actual native BF16 motif features required')
                if any(bool(features[k].any()) for k in ('is_motif_atom_with_fixed_coord','is_motif_atom_with_fixed_seq')):
                    raise ValueError('Visible conditioning forbidden')
                motif_keys=[k for k in features if k.startswith('is_motif')]
                if any(bool(features[k].any()) for k in motif_keys):
                    raise ValueError('Any visible/unindexed motif condition is forbidden')
                report['all_false_motif_feature_keys']=motif_keys
                source_input=tree_record(features)
                report['original_native_input']=source_input
                state=capture_rng()
                for variant in ORDER:
                    branch_features=independent_features(features)
                    assert_independent_storage(features,branch_features)
                    # Check the actual copied input before invoking either implementation.
                    copied_input=tree_record(branch_features)
                    if copied_input!=source_input or tree_record(features)!=source_input:
                        raise ValueError('Feature copy changed original input identity or layout')
                    restore_rng(state)
                    b={'variant':variant,'status':'started'}; report['branches'].append(b)
                    b.update(input_before=copied_input,source_input_before=tree_record(features),
                             tensor_storage_disjoint=True,rng_before=rng_record(),model_before=state_sha(network))
                    for key in counts: counts[key]=0
                    context=zero_mask_sinusoidal(initializer.motif_pos_embedder,args.source) if variant=='shortcut' else nullcontext(None)
                    with context as stats:
                        result=original(branch_features)
                        torch.cuda.synchronize()
                        b['output']=tree_record(result)
                        b['shortcut']=stats
                        del result
                    b.update(input_after=tree_record(branch_features),source_input_after=tree_record(features),
                             rng_after=rng_record(),model_after=state_sha(network),
                             dense_calls=dict(counts),motif_override_restored='forward' not in initializer.motif_pos_embedder.__dict__,status='completed')
                    del branch_features
                    write_json(out/'receipt.json',report)
                assert_equivalent(report['branches'])
                raise BoundaryComplete()
            initializer.forward=boundary
            return actual
        engine.initialize=initialized
        torch.cuda.reset_peak_memory_stats()
        try: engine.run(**{k:v for k,v in cfg.items() if k in run_keys})
        except BoundaryComplete: report['boundary_stop_observed']=True
        else: raise ValueError('Expected deliberate stop before native sampler')
        if entered!=1 or report['executed_denoiser_calls']!=0: raise ValueError('Invalid native execution boundary')
        report.update(status='passed',all_initializer_outputs_exact=True,original_repeat_exact=True,
                      independent_feature_copies=True,original_source_input_unchanged=True,
                      post_input_states_exact=True,permitted_native_input_change=NATIVE_RESHAPE,
                      source_after=verify_source(args.source))
    except Exception as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if initializer is not None and 'forward' in initializer.__dict__: del initializer.forward
        for handle in handles: handle.remove()
        report['initializer_override_restored']=initializer is not None and 'forward' not in initializer.__dict__
        report['motif_override_restored']=initializer is not None and 'forward' not in initializer.motif_pos_embedder.__dict__
        if torch.cuda.is_initialized():
            report['peak_gpu_allocated_bytes']=torch.cuda.max_memory_allocated()
            report['peak_gpu_reserved_bytes']=torch.cuda.max_memory_reserved()
        report['elapsed_seconds']=time.monotonic()-started
        write_json(out/'receipt.json',report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','checkpoint','checkpoint-receipt','prepared','output','protocol'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--threads',type=int,default=8)
    run(parser.parse_args())


if __name__=='__main__': main()
