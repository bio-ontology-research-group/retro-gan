#!/usr/bin/env python3
"""Separate GPU equivalence experiment: two fresh seed17 native200-step engines.

Only the verified motif-distance shortcut differs. All native initializer tensor
bytes, complete final atom coordinates/identities and RNG states must match.
Neither this harness nor its outputs are a scientific benchmark draw.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time

from retro_gan.models.joint_diffusion import file_sha,fresh,write_json,verify_source,verify_checkpoint,validate_case,PARSER_FIXTURE_SHA
from retro_gan.models.rfd3_zero_mask import zero_mask_sinusoidal
from smoke_rfd3_zero_mask import state_sha

COMPARE_KEYS=('source','checkpoint','prepared_manifest','seed','steps','samples','low_memory_mode','fabric_precision_class',
    'fabric_precision_value','torch_version','gpu','model_state_sha256_before','model_state_sha256_after',
    'initializer_feature_sha256','initializer_calls','initializer_rng_before','initializer_rng_after',
    'sampler_rng_before','sampler_rng_after','dense_downstream_calls')


class EquivalenceMismatch(ValueError):
    def __init__(self,diagnostics):
        self.diagnostics=diagnostics
        super().__init__('Exact equivalence failed; quantitative differences retained')


def tensor_record(value):
    import torch
    value=value.detach()
    if not bool(torch.isfinite(value).all()):raise ValueError('Nonfinite native tensor')
    data=value.contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()
    return {'dtype':str(value.dtype),'shape':list(value.shape),'sha256':hashlib.sha256(data).hexdigest(),'finite':True}


def rng_record():
    import numpy as np
    import torch
    digest=lambda x:hashlib.sha256(x).hexdigest()
    return {'python':digest(pickle.dumps(random.getstate())),'numpy':digest(pickle.dumps(np.random.get_state())),
        'torch_cpu':digest(torch.get_rng_state().numpy().tobytes()),
        'torch_cuda':[digest(x.cpu().numpy().tobytes()) for x in torch.cuda.get_rng_state_all()]}


def validate_inputs(args):
    case=json.loads((args.prepared/'case.json').read_text());validate_case(case)
    manifest=json.loads((args.prepared/'manifest.json').read_text())
    if case['expected_polymers']!={'protein':80,'rna':40}:raise ValueError('Only the original80aa40nt development input is approved')
    if (file_sha(args.prepared/'case.json')!=manifest['case_sha256'] or file_sha(args.prepared/'input.json')!=manifest['input_sha256']
            or file_sha(args.prepared/'parser_template.pdb')!=PARSER_FIXTURE_SHA
            or json.loads((args.prepared/'input.json').read_text())!={case['kind']:case['specification']}):
        raise ValueError('Exact native case/parser fixture/input binding changed')
    return manifest


def worker(args):
    import numpy as np
    import torch
    from hydra import compose,initialize_config_dir
    from omegaconf import OmegaConf
    from rfd3na.engine import RFD3InferenceEngine,RFD3InferenceConfig
    from rfd3na._core.training.EMA import EMA
    from rfd3na.model.RFD3 import RFD3
    out=fresh(args.output);started=time.monotonic()
    report={'status':'started','variant':args.variant,'implementation_sha256':file_sha(__file__),
        'helper_sha256':file_sha(Path(__file__).parents[1]/'src/retro_gan/models/rfd3_zero_mask.py'),
        'seed':17,'steps':200,'samples':1,'low_memory_mode':False,'initializer_calls':[],
        'model_forward_calls':0,'scope':'Independent software equivalence validation, not scientific output selection'}
    stack=ExitStack();handles=[];network=None
    try:
        if os.environ.get('RFD3_LOW_MEMORY_MODE') not in (None,'0'):raise ValueError('Official low-memory mode must remain disabled')
        if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():raise ValueError('One BF16 GPU required')
        torch.set_num_threads(args.threads)
        report.update(source=verify_source(args.source),checkpoint=verify_checkpoint(args.checkpoint,args.checkpoint_receipt),
            prepared_manifest=validate_inputs(args),torch_version=torch.__version__,
            gpu=torch.cuda.get_device_properties(0).name,gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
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
        initialize=engine.initialize;model_forward=engine._model_forward
        counts={'process_pll':0,'project_pll':0}
        def counted(name):
            def hook(*unused):counts[name]+=1
            return hook
        def initialized():
            nonlocal network
            actual_cfg=initialize()
            if network is not None:return actual_cfg
            network=engine.trainer.state['model']
            if hasattr(network,'module'):network=network.module
            if not isinstance(network,EMA) or network.training:raise ValueError('Expected the actual official EMA inference shadow')
            network=network.shadow
            if type(network) is not RFD3 or network.training or network.token_initializer.use_chunked_pll:
                raise ValueError('Unchanged dense RFD3 inference model required')
            precision=engine.trainer.fabric._precision
            report['fabric_precision_class']=type(precision).__name__
            report['fabric_precision_value']=str(getattr(precision,'precision',None))
            if report['fabric_precision_value']!='bf16-mixed':raise ValueError('Native BF16 mixed precision required')
            report['model_state_sha256_before']=state_sha(network)
            initializer=network.token_initializer
            def inspect_features(module,inputs):
                f=inputs[0]
                if not torch.is_autocast_enabled('cuda') or torch.get_autocast_dtype('cuda')!=torch.bfloat16:
                    raise ValueError('Actual native initializer is not under CUDA BF16 autocast')
                if any(bool(f[n].any()) for n in ('is_motif_atom_with_fixed_coord','is_motif_atom_with_fixed_seq')):
                    raise ValueError('Visible motif condition in development input')
                if not bool(torch.isfinite(f['motif_pos']).all()) or bool((f['motif_pos']!=0).any()):
                    raise ValueError('Actual motif coordinates are not finite exactzero')
                report['initializer_feature_sha256']={k:tensor_record(v) for k,v in f.items() if isinstance(v,torch.Tensor)}
                report['initializer_rng_before']=rng_record()
            def inspect_outputs(module,inputs,outputs):
                report['initializer_calls'].append({k:tensor_record(v) for k,v in outputs.items()})
                tensors=out/'initializer_tensors';tensors.mkdir(exist_ok=False)
                for name,value in outputs.items():
                    # BF16→FP32 is lossless; cast on CPU so the audit does not add
                    # a large FP32 GPU allocation to either measured run.
                    np.save(tensors/(name+'.npy'),value.detach().cpu().float().numpy(),allow_pickle=False)
                report['initializer_rng_after']=rng_record()
            handles.extend([initializer.register_forward_pre_hook(inspect_features),initializer.register_forward_hook(inspect_outputs)])
            handles.extend(getattr(initializer,n).register_forward_hook(counted(n)) for n in counts)
            if args.variant=='motif-shortcut':report['shortcut']=stack.enter_context(zero_mask_sinusoidal(initializer.motif_pos_embedder,args.source))
            return actual_cfg
        def observed_forward(batch):
            report['model_forward_calls']+=1;report['sampler_rng_before']=rng_record()
            outputs=model_forward(batch)
            report['sampler_rng_after']=rng_record()
            if len(outputs)!=1:raise ValueError('Expected exactly one native sampled structure')
            atoms=outputs[0].atom_array
            if not np.isfinite(atoms.coord).all():raise ValueError('Native sample has nonfinite coordinates')
            np.savez_compressed(out/'raw_atoms.npz',coordinates=atoms.coord,chain=atoms.chain_id,
                residue_id=atoms.res_id,residue=atoms.res_name,atom=atoms.atom_name,element=atoms.element)
            report['raw_atoms_sha256']=file_sha(out/'raw_atoms.npz')
            return outputs
        engine.initialize=initialized;engine._model_forward=observed_forward
        torch.cuda.reset_peak_memory_stats()
        engine.run(**{k:v for k,v in cfg.items() if k in run_keys})
        torch.cuda.synchronize()
        if network is None or report['model_forward_calls']!=1 or len(report['initializer_calls'])!=1:
            raise ValueError('Expected one native complete sampler/initializer call')
        if counts!={'process_pll':1,'project_pll':1}:raise ValueError('Dense learned downstream operations were skipped')
        if report['initializer_rng_before']!=report['initializer_rng_after']:raise ValueError('Initializer consumed RNG')
        if args.variant=='motif-shortcut' and (report['shortcut']['fast_calls']!=1 or report['shortcut']['fallback_calls']!=0):
            raise ValueError('Expected exactly one guarded motif shortcut')
        report['model_state_sha256_after']=state_sha(network)
        if report['model_state_sha256_after']!=report['model_state_sha256_before']:raise ValueError('Checkpoint tensors changed')
        report.update(status='passed',dense_downstream_calls=counts,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),weights_unchanged=True,source_after=verify_source(args.source))
    except Exception as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        stack.close()
        for handle in handles:handle.remove()
        if network is not None:report['instance_forward_restored']='forward' not in network.token_initializer.motif_pos_embedder.__dict__
        report['elapsed_seconds']=time.monotonic()-started;write_json(out/'receipt.json',report)


def compare(baseline,optimized,root):
    import numpy as np
    for report in (baseline,optimized):
        if report['status']!='passed':raise ValueError('Both native runs must complete before comparison')
    differences={'mismatched_receipt_fields':[key for key in COMPARE_KEYS if baseline[key]!=optimized[key]],'initializer_tensors':{}}
    configs=[dict(x['resolved_inference_config']) for x in (baseline,optimized)]
    for cfg in configs:cfg.pop('out_dir')
    if configs[0]!=configs[1]:differences['mismatched_receipt_fields'].append('resolved_inference_config')
    for name in set(baseline['initializer_calls'][0])|set(optimized['initializer_calls'][0]):
        paths=[root/variant/'initializer_tensors'/(name+'.npy') for variant in ('baseline','motif-shortcut')]
        if not all(p.is_file() for p in paths):
            differences['initializer_tensors'][name]={'missing_tensor_artifact':True};continue
        a,b=[np.load(p,mmap_mode='r',allow_pickle=False) for p in paths]
        same_shape=a.shape==b.shape
        differences['initializer_tensors'][name]={'shapes':[list(a.shape),list(b.shape)],'exactly_equal':same_shape and np.array_equal(a,b),
            'max_absolute_difference':float(np.max(np.abs(a-b))) if same_shape else None,
            'differing_values':int(np.count_nonzero(a!=b)) if same_shape else None}
    with np.load(root/'baseline/raw_atoms.npz',allow_pickle=False) as a,np.load(root/'motif-shortcut/raw_atoms.npz',allow_pickle=False) as b:
        differences['mismatched_atom_fields']=[key for key in set(a.files)|set(b.files)
            if key not in a.files or key not in b.files or a[key].dtype!=b[key].dtype or not np.array_equal(a[key],b[key])]
        coordinates_match=a['coordinates'].shape==b['coordinates'].shape
        differences['coordinate_max_absolute_difference']=float(np.max(np.abs(a['coordinates']-b['coordinates']))) if coordinates_match else None
        differences['coordinate_RMS_difference']=float(np.sqrt(np.mean((a['coordinates'].astype('float64')-b['coordinates'])**2))) if coordinates_match else None
        differences['coordinate_shapes']=[list(a['coordinates'].shape),list(b['coordinates'].shape)]
        differences['identity_differing_values']={key:int(np.count_nonzero(a[key]!=b[key]))
            if key in a.files and key in b.files and a[key].shape==b[key].shape else None
            for key in set(a.files)|set(b.files) if key!='coordinates'}
        atom_count=len(a['coordinates'])
    if (differences['mismatched_receipt_fields'] or differences['mismatched_atom_fields']
            or any(v.get('exactly_equal') is not True for v in differences['initializer_tensors'].values())):
        raise EquivalenceMismatch(differences)
    return {'status':'passed','all_initializer_tensor_bytes_exactly_equal':True,'full_native_atom_coordinates_exactly_equal':True,
        'all_native_residue_atom_and_chain_identities_equal':True,'final_atom_count':atom_count,'coordinate_max_absolute_difference':0.0,
        'all_RNG_states_equal':True,'weights_unchanged':True,'steps_per_fresh_engine':200,'seed':17,
        'quantitative_comparison':differences,
        'scope':'80aa40nt software equivalence only; no full-size capacity or new scientific benchmark result'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','checkpoint','checkpoint-receipt','prepared','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--variant',choices=['baseline','motif-shortcut'],help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.variant:return worker(args)
    out=fresh(args.output);report={'status':'started','runs':{},'no_retries':True,'fresh_native_engines':2}
    try:
        for variant in ('baseline','motif-shortcut'):
            command=[sys.executable,str(Path(__file__).resolve()),'--variant',variant,'--output',str((out/variant).resolve()),'--threads',str(args.threads)]
            for key in ('source','checkpoint','checkpoint_receipt','prepared'):
                command+=['--'+key.replace('_','-'),str(getattr(args,key).resolve())]
            report['runs'][variant]={'command':command};write_json(out/'comparison.json',report)
            with (out/(variant+'.log')).open('x') as log:result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            report['runs'][variant]['returncode']=result.returncode
            if result.returncode:raise RuntimeError('Native '+variant+' failed; raw artifacts retained, no retry')
        values=[json.loads((out/variant/'receipt.json').read_text()) for variant in ('baseline','motif-shortcut')]
        report.update(compare(*values,out))
        report['native_receipt_sha256']={variant:file_sha(out/variant/'receipt.json') for variant in ('baseline','motif-shortcut')}
    except Exception as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        if isinstance(exc,EquivalenceMismatch):report['quantitative_comparison']=exc.diagnostics
        raise
    finally:write_json(out/'comparison.json',report)


if __name__=='__main__':main()
