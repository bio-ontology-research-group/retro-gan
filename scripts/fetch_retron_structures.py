#!/usr/bin/env python3
"""Cache primary RCSB retron search metadata and coordinates with source hashes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('data/structure_reference'));p.add_argument('--coordinates',action='store_true');a=p.parse_args();root=a.output;root.mkdir(parents=True,exist_ok=True)
 records=[];failures=[]
 started=datetime.now(timezone.utc).isoformat()
 manifest_path=root/'download_manifest.json'
 previous=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
 previous_records={r['path']:r for r in previous.get('files',[])}
 previous_sha=hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.exists() else None
 def fetch(url,relative):
  path=root/relative;path.parent.mkdir(parents=True,exist_ok=True)
  reused=path.exists();downloaded=None
  if not reused:
   with urllib.request.urlopen(url,timeout=60) as response:data=response.read()
   partial=path.with_suffix(path.suffix+'.partial');partial.write_bytes(data);partial.rename(path);downloaded=datetime.now(timezone.utc).isoformat()
  data=path.read_bytes();old=previous_records.get(str(relative),{})
  if reused and old.get('sha256') and old['sha256']!=hashlib.sha256(data).hexdigest():raise ValueError('Cached file checksum differs from original manifest: '+str(relative))
  records.append({'path':str(relative),'url':url,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'cache_reused':reused,'source_download_utc':downloaded if not reused else old.get('source_download_utc'),'cache_file_mtime_utc':datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat()});return data
 query={'query':{'type':'terminal','service':'full_text','parameters':{'value':'retron'}},'return_type':'entry','request_options':{'return_all_hits':True}}
 url='https://search.rcsb.org/rcsbsearch/v2/query?json='+urllib.parse.quote(json.dumps(query))
 result=json.loads(fetch(url,Path('search_response.json')))
 def entry(identifier):
  try:
   data=json.loads(fetch('https://data.rcsb.org/rest/v1/core/entry/'+identifier,Path('metadata')/(identifier+'.json')))
   entities=[]
   for entity_id in data['rcsb_entry_container_identifiers'].get('polymer_entity_ids',[]):
    entity=json.loads(fetch(f'https://data.rcsb.org/rest/v1/core/polymer_entity/{identifier}/{entity_id}',Path('entities')/(identifier+'_'+entity_id+'.json')));entities.append(entity)
   relevant=any('retron' in e.get('rcsb_polymer_entity',{}).get('pdbx_description','').lower() for e in entities) or 'retron' in data['struct']['title'].lower()
   if a.coordinates and relevant:
    fetch(f'https://files.rcsb.org/download/{identifier}.cif.gz',Path('coordinates')/(identifier+'.cif.gz'))
   print(identifier,data['struct']['title'],'relevant',relevant,flush=True)
  except Exception as error:failures.append({'pdb_id':identifier,'error':str(error)});print(identifier,'ERROR',error,flush=True)
 with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(entry,[x['identifier'] for x in result['result_set']]))
 (root/'download_manifest.json').write_text(json.dumps({'snapshot_run_started_utc':started,'snapshot_run_completed_utc':datetime.now(timezone.utc).isoformat(),'previous_manifest_sha256':previous_sha,'timestamp_note':'source_download_utc is unknown for legacy cached files; snapshot time is not a new source retrieval','query':query,'search_hit_count':result['total_count'],'license':'CC0-1.0','license_url':'https://www.wwpdb.org/about/usage-policies','files':sorted(records,key=lambda x:x['path']),'failures':failures},indent=2)+'\n')
 if failures:raise SystemExit('Some source requests failed; see download_manifest.json')

if __name__=='__main__':main()
