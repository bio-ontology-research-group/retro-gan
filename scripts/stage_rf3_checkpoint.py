"""Selective RF3 predictor checkpoint staging; no other models or reference databases."""
import argparse,hashlib,json,os,shutil,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
url='https://files.ipd.uw.edu/pub/rf3/rf3_foundry_01_24_latest_remapped.ckpt'
size=3038876446
a.output.mkdir(parents=True,exist_ok=True);target=a.output/'rf3_foundry_01_24_latest_remapped.ckpt'
if target.exists():raise FileExistsError(target)
part=target.with_suffix('.ckpt.part');h=hashlib.sha256();n=0
with urllib.request.urlopen(url,timeout=180) as src,part.open('xb') as dst:
    while chunk:=src.read(8*1024*1024):dst.write(chunk);h.update(chunk);n+=len(chunk)
    dst.flush();os.fsync(dst.fileno())
if n!=size:raise ValueError(f'Unexpected checkpoint size:{n}')
part.rename(target);target.chmod(0o444);shutil.copyfile(a.source/'LICENSE.md',a.output/'LICENSE.md')
manifest={'source_url':url,'bytes':n,'sha256':h.hexdigest(),'upstream_checksum_available':False,
 'foundry_revision':'1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb','license':'BSD-3-Clause','slurm_job_id':os.environ.get('SLURM_JOB_ID')}
(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest),flush=True)
