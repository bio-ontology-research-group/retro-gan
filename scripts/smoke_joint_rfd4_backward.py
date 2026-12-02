#!/usr/bin/env python
"""Software-only CPU native-loss gradient check: no optimizer and no adapter export."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import time
import numpy as np
import torch
from omegaconf import OmegaConf
from peft import get_peft_model_state_dict
from rfproteina.proteina import Proteina
from rfproteina.utils.lora import add_lora_adapter
from rfproteina.datapipes.pipeline import build_design_validation_pipeline
from rfproteina.inference_utils.datasets import DesignProblemDataset
from rfproteina.datapipes.collate import collate_batch
from retro_gan.models.joint_diffusion import file_sha,fresh,write_json
from retro_gan.models.joint_rfd4 import verify_release
from retro_gan.models.joint_rfd4_invariance import assert_free_conditions
from retro_gan.models.joint_rfd4_training import objective,polymer_diagnostics,tensor_hash,seed_all

p=argparse.ArgumentParser(description=__doc__)
for name in ['source','bundle','prepared','output']:p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--threads',type=int,default=8);args=p.parse_args()
started=time.monotonic();out=fresh(args.output);release=verify_release(args.source,args.bundle)
preflight=json.loads((args.prepared/'receipt.json').read_text())
if preflight['status']!='passed' or preflight['release']!=release or file_sha(args.prepared/'input.cif')!=preflight['input_sha256']:
    raise ValueError('Verified development CPU input required')
if torch.cuda.is_available():raise ValueError('This check must run without an allocated GPU')
torch.set_num_threads(args.threads);seed_all(17)
dataset=DesignProblemDataset(str(args.prepared/'input.cif'),transform=build_design_validation_pipeline(metrics_tags=[]),num_replicates=1)
sample=dataset[0];assert_free_conditions(sample['atom_array'])
batch=collate_batch([sample],schema='rfproteina.datapipes.schema.proteina.ProteinaDataSample')
model=Proteina.from_pretrained(args.bundle,local_files_only=True,device='cpu',nn_overrides={'attention_type':'torch','tri_mult_backend':'torch'})
add_lora_adapter(model,OmegaConf.create({'backend':'peft','r':8,'lora_alpha':16,'lora_dropout':0.,'train_bias':'none','target_modules':['to_qkv','to_out_node']}))
model.train();model.autoencoder.eval()
params=[v for v in model.parameters() if v.requires_grad]
initial=tensor_hash(get_peft_model_state_dict(model.nn).items())
with torch.enable_grad():
    loss,terms,batch,outputs,optimized=objective(model,batch,time_level=.5)
    diagnostics=polymer_diagnostics(model,batch,outputs);gradients={}
    for polymer,values in diagnostics.items():
        grad=torch.autograd.grad(sum(v.mean() for v in values.values()),params,retain_graph=True,allow_unused=True)
        norm=sum(float(g.square().sum()) for g in grad if g is not None)**.5
        if not np.isfinite(norm) or norm<=0:raise ValueError(f'Missing nonzero finite {polymer} gradient')
        gradients[polymer]={'gradient_l2':norm,'modality_losses':{k:float(v.mean()) for k,v in values.items()}}
    if not torch.isfinite(loss):raise ValueError('Nonfinite native joint loss')
    loss.backward()
if any(x.requires_grad or x.grad is not None for x in model.autoencoder.parameters()):raise ValueError('Frozen AE received trainable gradients')
if initial!=tensor_hash(get_peft_model_state_dict(model.nn).items()):raise ValueError('Gradient-only check changed adapter weights')
receipt={'status':'passed','scope':'Software validation on exposed development scaffold only; not retron adaptation or a model-selection score',
    'optimizer_steps':0,'saved_adapter':False,'source':release,'prepared_receipt_sha256':file_sha(args.prepared/'receipt.json'),
    'native_joint_loss':float(loss.detach()),'native_loss_terms':{k:float(v.detach().mean()) for k,v in terms.items()},'optimized_terms':optimized,
    'both_polymer_gradient_audit':gradients,'autoencoder_frozen_no_gradients':True,'adapter_weights_unchanged':True,
    'elapsed_seconds':time.monotonic()-started,'nn_backend_overrides':{'attention_type':'torch','tri_mult_backend':'torch'},
    'precision':'CPU FP32','software':{k:importlib.metadata.version(k) for k in ['torch','atomworks','peft']},
    'training_implementation_sha256':file_sha(Path(__file__).resolve().parents[1]/'src/retro_gan/models/joint_rfd4_training.py'),
    'smoke_implementation_sha256':file_sha(Path(__file__))}
write_json(out/'receipt.json',receipt);print(json.dumps(receipt),flush=True)
