#!/usr/bin/env python3
"""Fetch missing exact artifacts from an existing SHA-bound recovery manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request


def fetch(row,output):
    name=Path(urllib.parse.unquote(urllib.parse.urlparse(row['url']).path)).name
    target=output/name
    def digest(path):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        return h.hexdigest()
    if target.exists():
        if digest(target)!=row['sha256']:raise ValueError('Existing artifact hash mismatch')
    else:
        part=target.with_name(target.name+'.part');h=hashlib.sha256()
        with urllib.request.urlopen(row['url'],timeout=120) as src,part.open('xb') as dst:
            while chunk:=src.read(1024*1024):dst.write(chunk);h.update(chunk)
        if h.hexdigest()!=row['sha256']:raise ValueError('Downloaded artifact hash mismatch')
        part.rename(target)
    result={**row,'path':name,'bytes':target.stat().st_size};print(json.dumps({'artifact':name,'bytes':result['bytes'],'verified':True}),flush=True);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--recovery-manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=json.loads(a.recovery_manifest.read_text());a.output.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(lambda x:fetch(x,a.output),r['missing']))
    (a.output/'download_manifest.json').write_text(json.dumps({'files':rows,'all_SHA256_match_existing_lock':True},indent=2)+'\n')

if __name__=='__main__':main()
