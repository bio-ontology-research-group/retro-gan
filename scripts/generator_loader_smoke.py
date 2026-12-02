#!/usr/bin/env python3
"""CPU-only real pretrained model update/reload compatibility receipt."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
from types import SimpleNamespace
import torch
from retro_gan.models.generator import load_model,save_adapter,batch_tensors,score_rows,tokenizers
from retro_gan.models.generator_data import fresh_directory,file_sha,write_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();out=fresh_directory(a.output)
torch.set_num_threads(2);torch.manual_seed(17)
args=SimpleNamespace(checkpoint=a.checkpoint,device='cpu',batch_size=1)
pt,rt=tokenizers(a.checkpoint)
row=dict(pair_id='synthetic-loader-smoke',evaluation_group='synthetic',rna_family=None,rna_sequence='ACGUACGU',
    input_ids=pt('ACDEFGHIK')['input_ids'],labels=rt('bjzubjzu')['input_ids'])
model=load_model(args,train=True);model.train()
optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
loss=model(**batch_tensors([row],'protein','cpu')).loss
if not torch.isfinite(loss):raise ValueError('Nonfinite synthetic loss')
loss.backward();optimizer.step()
expected=score_rows(model,[row],'protein',args)[0]['nll']
save_adapter(model,out/'synthetic-adapter',{'purpose':'one synthetic compatibility update; no biological training'})
restored=load_model(args,out/'synthetic-adapter')
actual=score_rows(restored,[row],'protein',args)[0]['nll']
if abs(expected-actual)>1e-5:raise ValueError('Saved adapter reload changed likelihood')
receipt={'status':'passed','biological_training':False,'synthetic_loss_before_update':float(loss.detach()),
    'synthetic_nll_after_update':expected,'reloaded_nll':actual,'python':platform.python_version(),
    'software':{n:importlib.metadata.version(n) for n in ('torch','transformers','peft','tokenizers','safetensors','accelerate')},
    'hostname':platform.node(),'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
    'checkpoint_provenance_sha256':file_sha(a.checkpoint/'provenance.json'),
    'source_sha256':{name:file_sha(name) for name in ('src/retro_gan/models/generator.py','src/retro_gan/models/generator_data.py','scripts/generator_loader_smoke.py')}}
write_json(out/'receipt.json',receipt);print(json.dumps(receipt,indent=2))
