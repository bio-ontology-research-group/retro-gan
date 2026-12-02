#!/usr/bin/env python
"""CPU software validation only: development adapter update, checkpoint resume and strict reload."""
from __future__ import annotations
import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time

from retro_gan.models.joint_diffusion import file_sha,fresh,write_json
from retro_gan.models.joint_rfd4 import verify_release,SCAFFOLD_SHA
from retro_gan.models import joint_rfd4_training as training


def assert_same_tree(left,right,path='state'):
    """Exact optimizer/RNG equality; no scalar tolerance masks failed resume."""
    import numpy as np
    import torch
    if isinstance(left,torch.Tensor):
        okay=isinstance(right,torch.Tensor) and left.dtype==right.dtype and torch.equal(left,right)
    elif isinstance(left,np.ndarray):okay=isinstance(right,np.ndarray) and np.array_equal(left,right)
    elif isinstance(left,dict):
        if not isinstance(right,dict) or set(left)!=set(right):raise ValueError(f'Resume mapping changed: {path}')
        for key in left:assert_same_tree(left[key],right[key],f'{path}.{key}')
        return
    elif isinstance(left,(tuple,list)):
        if type(left)!=type(right) or len(left)!=len(right):raise ValueError(f'Resume sequence changed: {path}')
        for i,(a,b) in enumerate(zip(left,right)):assert_same_tree(a,b,f'{path}[{i}]')
        return
    else:okay=type(left)==type(right) and left==right
    if not okay:raise ValueError(f'Exact state mismatch: {path}')


def tensor_leaves(value,path='output'):
    import torch
    if isinstance(value,torch.Tensor):return [(path,value.detach().cpu().clone())]
    if isinstance(value,dict):return [item for key,child in value.items() for item in tensor_leaves(child,f'{path}.{key}')]
    if isinstance(value,(list,tuple)):return [item for i,child in enumerate(value) for item in tensor_leaves(child,f'{path}[{i}]')]
    return []


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','bundle','prepared','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--threads',type=int,default=8);args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in (None,'','-1'):raise ValueError('CPU-only smoke refuses a visible GPU allocation')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    import rfproteina
    from omegaconf import OmegaConf
    from peft import get_peft_model_state_dict
    from rfproteina.proteina import Proteina
    from rfproteina.utils.lora import add_lora_adapter,save_lora_adapter,load_lora_adapter
    from rfproteina.datapipes.pipeline import build_design_validation_pipeline
    from rfproteina.inference_utils.datasets import DesignProblemDataset
    from rfproteina.datapipes.collate import collate_batch
    from retro_gan.models.joint_rfd4_invariance import assert_free_conditions
    started=time.monotonic();release=verify_release(args.source,args.bundle)
    if not Path(rfproteina.__file__).resolve().is_relative_to(args.source.resolve()):raise ValueError('Imported RFD4 source mismatch')
    preflight=json.loads((args.prepared/'receipt.json').read_text())
    if (preflight.get('status')!='passed' or preflight.get('release')!=release
        or preflight.get('expected_polymers')!={'protein':80,'rna':38}
        or preflight.get('scaffold_source_sha256')!=SCAFFOLD_SHA
        or file_sha(args.prepared/'input.cif')!=preflight.get('input_sha256')):
        raise ValueError('Only the verified exposed 80-aa/38-nt development scaffold is eligible for this software smoke')
    if torch.cuda.is_available():raise ValueError('CPU-only smoke unexpectedly sees CUDA')
    out=fresh(args.output)
    (out/'SOFTWARE_VALIDATION_ONLY.txt').write_text('Exposed development-fixture software test. Not retron training. Not eligible for scientific selection, production inference, or the matched benchmark. No qualified-data receipt or training.json is produced.\n')
    scope={'scope':'Software validation on exposed development scaffold only; no scientific training or model selection',
        'production_eligible':False,'qualified_training_dataset':False,'generated_designs':0}
    torch.set_num_threads(args.threads);training.seed_all(training.PROTOCOL['seed'])
    dataset=DesignProblemDataset(str(args.prepared/'input.cif'),transform=build_design_validation_pipeline(metrics_tags=[]),num_replicates=1)
    sample=dataset[0];assert_free_conditions(sample['atom_array'])
    clean_batch=collate_batch([sample],schema='rfproteina.datapipes.schema.proteina.ProteinaDataSample')
    backend={'attention_type':'torch','tri_mult_backend':'torch'}
    model=Proteina.from_pretrained(args.bundle,local_files_only=True,device='cpu',nn_overrides=backend)
    protocol=training.PROTOCOL
    add_lora_adapter(model,OmegaConf.create({'backend':'peft','r':protocol['rank'],'lora_alpha':protocol['alpha'],
        'lora_dropout':protocol['dropout'],'train_bias':'none','target_modules':protocol['target_modules']}))
    params=[value for value in model.parameters() if value.requires_grad]
    names=[name for name,value in model.named_parameters() if value.requires_grad]
    if not names or any(not name.startswith('nn.') or 'lora_' not in name for name in names):
        raise ValueError('Only shared-denoiser LoRA weights may receive updates')
    frozen=lambda:training.tensor_hash((name,value) for name,value in model.named_parameters() if not value.requires_grad)
    adapter=lambda:{key:value.detach().cpu().clone() for key,value in get_peft_model_state_dict(model.nn).items()}
    initial_frozen=frozen();initial_adapter=training.tensor_hash(adapter().items())
    learning_rate=1e-5
    optimizer=torch.optim.AdamW(params,lr=learning_rate,weight_decay=protocol['weight_decay'])
    sampler=random.Random(protocol['seed']);order=[];draws=[];gradient_audit={};step_calls=0

    def update(audit=False):
        nonlocal step_calls
        model.train();model.autoencoder.eval();optimizer.zero_grad(set_to_none=True);losses=[]
        for micro in range(protocol['effective_batch']):
            if not order:order.extend([0]);sampler.shuffle(order)
            order.pop();draws.append('exposed_9e8z_software_fixture')
            total,terms,batch,outputs,optimized=training.objective(model,copy.deepcopy(clean_batch))
            if not torch.isfinite(total):raise ValueError('Nonfinite native optimized loss')
            if audit and micro==0:
                for polymer,values in training.polymer_diagnostics(model,batch,outputs).items():
                    gradients=torch.autograd.grad(sum(v.mean() for v in values.values()),params,retain_graph=True,allow_unused=True)
                    norm_sq=sum(float(g.detach().square().sum()) for g in gradients if g is not None)
                    if not np.isfinite(norm_sq) or norm_sq<=0:raise ValueError(f'{polymer} lacks finite nonzero adapter gradients')
                    gradient_audit[polymer]={'gradient_l2':norm_sq**.5,'native_modality_losses':{k:float(v.detach().mean()) for k,v in values.items()},
                        'scope':'Per-polymer gradients are diagnostic, not extra optimized terms'}
            (total/protocol['effective_batch']).backward()
            losses.append(float(total.detach()))
        norm=float(torch.nn.utils.clip_grad_norm_(params,protocol['gradient_clip_norm']))
        if not np.isfinite(norm):raise ValueError('Nonfinite total adapter gradient')
        if any(value.requires_grad or value.grad is not None for value in model.autoencoder.parameters()):
            raise ValueError('Frozen autoencoder received trainable gradients')
        optimizer.step();optimizer.zero_grad(set_to_none=True);step_calls+=1
        return {'microbatch_losses':losses,'gradient_norm':norm,'optimized_terms':optimized}

    first_update=update(audit=True);first_adapter=adapter();first_hash=training.tensor_hash(first_adapter.items())
    if first_hash==initial_adapter:raise ValueError('Actual AdamW update did not change the adapter')
    if frozen()!=initial_frozen:raise ValueError('First update changed frozen base/AE parameters')
    identity={**scope,'release':release,'development_preflight_sha256':file_sha(args.prepared/'receipt.json'),
        'learning_rate':learning_rate,'protocol':protocol,'purpose':'Checkpoint serialization/resume software test, not production training'}
    state={'update':1,'adapter':first_adapter,'optimizer':copy.deepcopy(optimizer.state_dict()),
        'rng':training.rng_snapshot(),'sampler_order':list(order),'sampler_rng':sampler.getstate(),
        'draws':list(draws),'gradient_audit':gradient_audit,'history':[],
        'best_loss':None,'best_step':None,'bad_checks':0,'best_adapter':None,'best_optimizer':None,'baseline_validation':None}
    checkpoint=out/'software_checkpoint_after_one_update'
    training.save_training_checkpoint(checkpoint,state,identity)
    # Continue immediately, without intervening evaluation/reseeding: the reference second update.
    uninterrupted=update();reference_adapter=adapter();reference_optimizer=copy.deepcopy(optimizer.state_dict())
    reference_rng=training.rng_snapshot();reference_draws=list(draws);reference_sampler=sampler.getstate()
    if frozen()!=initial_frozen:raise ValueError('Uninterrupted update changed frozen base/AE parameters')
    checkpoint_receipt=json.loads((checkpoint/'receipt.json').read_text())
    if (checkpoint_receipt.get('production_eligible') is not False
        or checkpoint_receipt['state_sha256']!=file_sha(checkpoint/'state.pt')
        or checkpoint_receipt['implementation_sha256']!=file_sha(Path(training.__file__))):
        raise ValueError('Saved software checkpoint identity/checksum mismatch')
    restored=torch.load(checkpoint/'state.pt',map_location='cpu',weights_only=False)
    training.restore_adapter_state(model,restored['adapter']);optimizer.load_state_dict(restored['optimizer'])
    order[:]=restored['sampler_order'];sampler.setstate(restored['sampler_rng']);draws[:]=restored['draws']
    training.restore_rng(restored['rng'])
    resumed=update()
    assert_same_tree(resumed,uninterrupted,'next_update_losses_and_gradient')
    assert_same_tree(adapter(),reference_adapter,'next_update_adapter')
    assert_same_tree(optimizer.state_dict(),reference_optimizer,'next_update_optimizer')
    assert_same_tree(training.rng_snapshot(),reference_rng,'next_update_rng')
    assert_same_tree(sampler.getstate(),reference_sampler,'next_update_sampler_rng')
    if draws!=reference_draws:raise ValueError('Resume changed software sample ordering')
    if frozen()!=initial_frozen:raise ValueError('Resumed update changed frozen base/AE parameters')
    # Export the first actual update, not a selected scientific model.
    training.restore_adapter_state(model,first_adapter);model.eval();model.autoencoder.eval()
    export=out/'software_test_adapter'
    save_lora_adapter(model,export)
    write_json(export/'software_validation_only.json',scope)

    def fixed_forward(candidate):
        training.seed_all(1729);candidate.eval();candidate.autoencoder.eval()
        with torch.no_grad():
            loss,terms,batch,outputs,optimized=training.objective(candidate,copy.deepcopy(clean_batch),time_level=.5)
        if not torch.isfinite(loss):raise ValueError('Nonfinite fixed-noise forward loss')
        return {'loss':loss.detach().cpu().clone(),'outputs':dict(tensor_leaves(outputs)),
            'terms':dict(tensor_leaves(terms)),'optimized_terms':optimized}

    before_reload=fixed_forward(model)
    reloaded=Proteina.from_pretrained(args.bundle,local_files_only=True,device='cpu',nn_overrides=backend)
    load_lora_adapter(reloaded,export)
    if training.tensor_hash(get_peft_model_state_dict(reloaded.nn).items())!=first_hash:
        raise ValueError('Official strict adapter reload changed tensors')
    if any(value.requires_grad for value in reloaded.parameters()):raise ValueError('Official inference reload must be frozen')
    after_reload=fixed_forward(reloaded)
    assert_same_tree(after_reload,before_reload,'strict_reload_fixed_forward')
    if frozen()!=initial_frozen:raise ValueError('Export/check operations changed original frozen base/AE parameters')
    receipt={**scope,'status':'passed','source':release,'development_preflight_sha256':file_sha(args.prepared/'receipt.json'),
        'protocol':protocol,'learning_rate':learning_rate,'physical_batch':1,'effective_batch':protocol['effective_batch'],
        'optimizer_step_calls':step_calls,'distinct_logical_updates':2,'exported_adapter_update':1,
        'repeat_update_is_resume_equality_test':True,'no_validation_selection_performed':True,
        'first_update':first_update,'both_polymer_gradient_audit':gradient_audit,
        'initial_adapter_state_sha256':initial_adapter,'first_update_adapter_state_sha256':first_hash,
        'second_update_adapter_state_sha256':training.tensor_hash(reference_adapter.items()),
        'frozen_base_and_AE_parameter_sha256':initial_frozen,'frozen_parameters_unchanged':True,
        'exact_resume_adapter_optimizer_rng_sampler_and_loss_equality':True,
        'strict_official_reload_tensor_and_forward_equality':True,
        'fixed_forward_noise_seed':1729,'fixed_forward_noise_time':.5,'fixed_forward_native_loss':float(before_reload['loss']),
        'fixed_forward_output_tensor_count':len(before_reload['outputs']),
        'checkpoint_receipt_sha256':file_sha(checkpoint/'receipt.json'),
        'software_adapter_file_sha256':file_sha(export/'adapter_model.safetensors'),
        'software_adapter_config_sha256':file_sha(export/'adapter_config.json'),
        'nn_backend_overrides':backend,'precision':'CPU FP32; GPU/BF16 backward remains untested',
        'elapsed_seconds':time.monotonic()-started,'software':{k:importlib.metadata.version(k) for k in ['torch','atomworks','peft']},
        'training_implementation_sha256':file_sha(Path(training.__file__)),'smoke_implementation_sha256':file_sha(Path(__file__))}
    write_json(out/'receipt.json',receipt)
    print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
