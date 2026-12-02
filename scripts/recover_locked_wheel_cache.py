#!/usr/bin/env python3
"""Read-only pip cache recovery: copy only artifacts matching a frozen lock SHA."""
import argparse
import email.parser
import hashlib
import json
from pathlib import Path
import re
import shutil
import urllib.parse
import zipfile


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--locked-artifacts',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Fallback output must be new')
    a.output.mkdir(parents=True)
    rows=json.loads(a.locked_artifacts.read_text());normalize=lambda x:re.sub(r'[-_.]+','-',x).lower()
    wanted={(normalize(r['name']),r['version']):r for r in rows};found={};scanned=0;rejected=0
    def accept(path,row):
        nonlocal rejected
        if row['name'] in found:return
        digest=sha(path)
        if digest!=row['sha256']:rejected+=1;return
        filename=Path(urllib.parse.unquote(urllib.parse.urlparse(row['url']).path)).name
        if filename in ('','.','..'):raise ValueError('Unsafe artifact name')
        target=a.output/filename;shutil.copyfile(path,target)
        found[row['name']]={**row,'path':filename,'bytes':target.stat().st_size,'cache_source':str(path)}
    for row in rows:
        h=hashlib.sha224(row['url'].encode()).hexdigest();path=a.cache/'http-v2'/Path(*h[:5])/(h+'.body')
        if path.is_file():accept(path,row)
    for path in (a.cache/'http-v2').rglob('*.body'):
        scanned+=1
        try:
            with path.open('rb') as f:
                if f.read(4)!=b'PK\x03\x04':continue
            with zipfile.ZipFile(path) as z:
                names=[n for n in z.namelist() if n.endswith('.dist-info/METADATA')]
                if len(names)!=1:continue
                metadata=email.parser.BytesParser().parsebytes(z.read(names[0]),headersonly=True)
                row=wanted.get((normalize(metadata['Name']),metadata['Version']))
            if row:accept(path,row)
        except (OSError,zipfile.BadZipFile,KeyError,TypeError):continue
    result={'locked_artifacts_sha256':sha(a.locked_artifacts),'source_cache_read_only':True,'all_copied_artifacts_match_lock_SHA256':True,'scanned_cache_bodies':scanned,'rejected_same_identity_wrong_digest':rejected,'files':list(found.values()),'missing':[r for r in rows if r['name'] not in found]}
    (a.output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'found':len(found),'missing':len(result['missing']),'bytes':sum(r['bytes'] for r in found.values())}),flush=True)

if __name__=='__main__':main()
