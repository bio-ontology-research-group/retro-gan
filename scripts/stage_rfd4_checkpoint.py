"""Download only the four pinned official RFD4 bundle files, never refold assets."""
import hashlib
import json
import os
import urllib.request
from pathlib import Path
import argparse

REV = '5ec66c399bf0b48727ab24e6b298dcf33864fa07'
BASE = f'https://huggingface.co/nvidia/RFD4-Proteina/resolve/{REV}/'
EXPECTED = {'model.safetensors': ('5b549dd61adb2f6c6b5cb95bda13f40f5e31556b4e6c755edc0ca6f011c68fb0',1742660596),
            'config.json': ('154ea927ab8005b7eac2d047a792147fb4606ab4878e496aa8414b6b40dad368',None),
            'release-checkpoints.json': (None,None), 'LICENSE': (None,None)}
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
manifest={'repository':'nvidia/RFD4-Proteina','revision':REV,'source_revision':'db115afc6ebd9e00157e22151dda3dea94b8f183',
          'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'pristine_baseline':True,'files':{}}
for name,(expected_sha,expected_size) in EXPECTED.items():
    out=a.output/name
    if out.exists():raise FileExistsError(out)
    part=out.with_suffix(out.suffix+'.part');h=hashlib.sha256();n=0
    with urllib.request.urlopen(BASE+name,timeout=180) as src, part.open('xb') as dst:
        while chunk:=src.read(8*1024*1024):dst.write(chunk);h.update(chunk);n+=len(chunk)
        dst.flush();os.fsync(dst.fileno())
    if expected_sha and h.hexdigest()!=expected_sha:raise ValueError(f'Official digest mismatch:{name}')
    if expected_size and n!=expected_size:raise ValueError(f'Official size mismatch:{name}')
    part.rename(out);out.chmod(0o444)
    manifest['files'][name]={'source_url':BASE+name,'bytes':n,'sha256':h.hexdigest(),'upstream_digest_checked':bool(expected_sha)}
    print(name,n,h.hexdigest(),flush=True)
(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
