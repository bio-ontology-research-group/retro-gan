"""Verify pinned RFD4 import, downloaded hashes and embedded autoencoder on CPU."""
import argparse,hashlib,importlib.metadata,json,os,struct
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
import torch,rfproteina,rfd4_proteina
source=Path('outputs/tools/rfd4-db115afc').resolve()
assert Path(rfproteina.__file__).resolve().is_relative_to(source)
bundle=Path('checkpoints/joint-codesign/rfd4');manifest=json.loads((bundle/'manifest.json').read_text())
for name,entry in manifest['files'].items():
    h=hashlib.sha256();n=0
    with (bundle/name).open('rb') as f:
        while chunk:=f.read(8*1024*1024):h.update(chunk);n+=len(chunk)
    assert h.hexdigest()==entry['sha256'] and n==entry['bytes'],name
with (bundle/'model.safetensors').open('rb') as f:
    size=struct.unpack('<Q',f.read(8))[0];assert size<64*1024*1024
    header=json.loads(f.read(size))
keys=[k for k in header if k!='__metadata__'];ae=[k for k in keys if 'autoencoder' in k.lower()]
if not ae:raise ValueError('No embedded autoencoder tensors found; inspect bundle before GPU')
receipt={'versions':{x:importlib.metadata.version(x) for x in ['torch','atomworks','rfd4-proteina','peft','biotite']},
         'cuda_initialized':torch.cuda.is_initialized(),'source_file':str(rfproteina.__file__),
         'bundle_sha256':manifest['files']['model.safetensors']['sha256'],'total_tensors':len(keys),
         'autoencoder_tensor_count':len(ae),'autoencoder_key_examples':ae[:8],'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
a.output.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
