#!/usr/bin/env python3
"""Verify the official confidence-weight digest and pin selective cached CCD files."""
import argparse
import hashlib
import json
from pathlib import Path

REVISION='6fdef46d763fee7fbb83ca5501ccceff43b85607'
WEIGHT_SHA='090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1'
CCD='ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL A C G U DA DC DG DT UNK N DN'.split()


def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as handle:
  for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
 return h.hexdigest()


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=Path('checkpoints/boltz2'));a=p.parse_args()
 records=[]
 for relative in ['boltz2_conf.ckpt']+[f'mols/{name}.pkl' for name in CCD]:
  path=a.cache/relative
  if not path.is_file() or path.is_symlink():raise ValueError('Missing/linked selective cache file: '+relative)
  digest=sha(path)
  if relative=='boltz2_conf.ckpt' and digest!=WEIGHT_SHA:raise ValueError('Confidence weight differs from official upstream LFS checksum')
  records.append({'path':relative,'bytes':path.stat().st_size,'sha256':digest})
 result={'model':'boltz2','upstream_repository':'boltz-community/boltz-2','revision':REVISION,'checkpoint_sha256':WEIGHT_SHA,'files':records,'source_cache':'ORIX existing Boltz cache, read-only copy','upstream_url':f'https://huggingface.co/boltz-community/boltz-2/tree/{REVISION}','confidence_weight_verified_against_upstream_LFS':True,'CCD_member_status':'cached upstream molecule files pinned individually; full molecule tar not copied or independently rehashed','affinity_weights_included':False,'inference_download_policy':'disabled; exact cache manifest required','license':'MIT (Boltz code and model)'}
 (a.cache/'manifest.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'files':len(records),'checkpoint_sha256':WEIGHT_SHA,'bytes':sum(r['bytes'] for r in records)}))

if __name__=='__main__':main()
