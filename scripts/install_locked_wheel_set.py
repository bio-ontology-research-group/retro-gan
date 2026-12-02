#!/usr/bin/env python3
"""Install an exact locked artifact set offline into an isolated environment."""
import argparse
import hashlib
import importlib.metadata
import json
import re
from pathlib import Path
import subprocess
import sys
import urllib.parse


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def locked_records(path,kind):
    records=[]
    for block in re.findall(r'^- '+kind+r': .*?(?=^- |\Z)',path.read_text(),re.M|re.S):
        fields={k:re.search(r'^  '+k+r': (.+)$',block,re.M).group(1).strip("'\"") for k in (['name','version','sha256'] if kind=='pypi' else ['sha256'])}
        fields['url']=block.splitlines()[0].split(': ',1)[1];records.append(fields)
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--locked-artifacts',type=Path,required=True);p.add_argument('--artifacts',type=Path,nargs='+',required=True);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--source-lock',type=Path,required=True);p.add_argument('--conda-lock',type=Path,required=True);a=p.parse_args()
    rows=json.loads(a.locked_artifacts.read_text());paths=[]
    expected=locked_records(a.source_lock,'pypi')
    normalized=[{k:r[k].strip("'\"") for k in ('name','version','sha256','url')} for r in rows]
    if sorted(normalized,key=lambda r:r['name'])!=sorted(expected,key=lambda r:r['name']):raise ValueError('Extracted artifacts differ from original full lock')
    if sorted(locked_records(a.source_lock,'conda'),key=lambda r:r['url'])!=sorted(locked_records(a.conda_lock,'conda'),key=lambda r:r['url']):raise ValueError('Conda subset differs from original package artifact identities')
    for row in rows:
        filename=Path(urllib.parse.unquote(urllib.parse.urlparse(row['url']).path)).name
        matches=[d/filename for d in a.artifacts if (d/filename).is_file()]
        if len(matches)!=1 or sha(matches[0])!=row['sha256']:raise ValueError('Missing/duplicate/changed locked artifact: '+filename)
        paths.append(str(matches[0]))
    command=[sys.executable,'-m','pip','install','--no-index','--no-deps','--no-build-isolation',*paths]
    subprocess.run(command,check=True)
    installed={r['name']:importlib.metadata.version(r['name']) for r in rows}
    for r in rows:
        if installed[r['name']]!=r['version'].strip("'\""):raise ValueError('Installed version differs from lock: '+r['name'])
    a.receipt.write_text(json.dumps({'status':'all_locked_PyPI_versions_verified','locked_artifacts_sha256':sha(a.locked_artifacts),'installed':installed,'command':command,'network_dependency_resolution':False,'original_full_lock_sha256':sha(a.source_lock),'conda_subset_lock_sha256':sha(a.conda_lock),'all_conda_artifacts_match_original_lock':True,'all_PyPI_artifacts_recomputed_from_original_lock':True},indent=2)+'\n')

if __name__=='__main__':main()
