#!/usr/bin/env python3
"""One frozen full-panel TRAIN-donor MSA case; native model/sampling unchanged."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as handle:
  for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
 return h.hexdigest()


def write(path,obj):
 temporary=path.with_name(path.name+'.writing')
 temporary.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def prepared_inventory(root):
 """Bind every processed input, including the files referenced by its manifest."""
 files={}
 for path in sorted(root.rglob('*')):
  if path.is_symlink():raise ValueError('Linked prepared artifact is forbidden')
  if path.is_file():files[str(path.relative_to(root))]={'sha256':sha(path),'bytes':path.stat().st_size}
 if 'manifest.json' not in files:raise ValueError('Prepared manifest missing')
 return files


def verify_prepared(root,receipt):
 if prepared_inventory(root)!=receipt['processed_files']:raise ValueError('Prepared artifact inventory changed')
 if sha(root/'manifest.json')!=receipt['processed_manifest_sha256']:raise ValueError('Prepared manifest changed')


def cache_check(cache,full=False):
 manifest_path=cache/'manifest.json';manifest=json.loads(manifest_path.read_text());verification=cache/'cpu_verification.json'
 if manifest['checkpoint_sha256']!='090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1':raise ValueError('Unexpected Boltz checkpoint identity')
 old=json.loads(verification.read_text()) if not full else None
 if old is not None and old['manifest_sha256']!=sha(manifest_path):raise ValueError('Cache manifest differs from CPU verification')
 stats={}
 for entry in manifest['files']:
  relative=Path(entry['path'])
  if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe cache path')
  p=cache/relative
  if not p.is_file() or p.is_symlink():raise ValueError('Missing/linked cache file')
  stat=p.stat();stats[str(relative)]={'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
  if stat.st_size!=entry['bytes']:raise ValueError('Cache file size changed')
  if full:
   if sha(p)!=entry['sha256']:raise ValueError('Cache file checksum mismatch')
  elif old['file_stats'][str(relative)]!=stats[str(relative)]:raise ValueError('Cache file changed after CPU checksum verification')
 if full:write(verification,{'manifest_sha256':sha(manifest_path),'file_stats':stats,'all_file_sha256_verified':True,'checkpoint_sha256':manifest['checkpoint_sha256']})
 return {'manifest_sha256':sha(manifest_path),'cpu_verification_sha256':sha(verification),'checkpoint_sha256':manifest['checkpoint_sha256'],'runtime_policy':'CPU verifies all SHA256; inference checks manifest SHA and exact file size/mtime against private verified cache'}


SOURCE_PANEL = Path('data/structure_reference/boltz_panel_v1/manifest.json')
DONOR_ROOT = Path('data/structure_reference/boltz_train_msa_calibration_v1')
PLAN_SHA = 'acff7537c22e0440cc00ff20a7afdcc4b024b125b9c1b79b5cb770eb277c9b63'


def msa_identity(case_id, derived_manifest, expected_sha256):
 from retro_gan.data.training_msa import POLICY,PAIRS_SHA,SPLIT_SHA
 from retro_gan.data.boltz_native_features import SOURCE_PANEL_SHA
 if sha(derived_manifest)!=expected_sha256 or sha(SOURCE_PANEL)!=SOURCE_PANEL_SHA:raise ValueError('Derived/frozen panel manifest changed')
 manifest=json.loads(derived_manifest.read_text());panel=json.loads(SOURCE_PANEL.read_text())
 if manifest['plan_sha256']!=PLAN_SHA or manifest['source_cohort_sha256']!=SOURCE_PANEL_SHA or manifest['policy']!=POLICY:raise ValueError('Derived condition differs from prospective policy')
 if len(manifest['cases'])!=49 or {r['case_id'] for r in manifest['cases']}!={r['case_id'] for r in panel['cases']}:raise ValueError('Derived panel must retain exact49 cases')
 original=next(r for r in panel['cases'] if r['case_id']==case_id)
 row=next(r for r in manifest['cases'] if r['case_id']==case_id)
 for key in ('pair_id','split','evaluation_group','rt_sha256','rna_sha256'):
  if row[key]!=original[key]:raise ValueError('Derived case molecular/split/group identity changed')
 donor_prepared=json.loads((DONOR_ROOT/'prepared.json').read_text())
 if sha(DONOR_ROOT/'prepared.json')!=manifest['donor_prepared_sha256'] or donor_prepared['pairs_sha256']!=PAIRS_SHA or donor_prepared['split_manifest_sha256']!=SPLIT_SHA:raise ValueError('TRAIN donor provenance changed')
 for name,digest in donor_prepared['files'].items():
  if Path(name).name!=name or sha(DONOR_ROOT/name)!=digest:raise ValueError('TRAIN donor source changed')
 if sha(DONOR_ROOT/'donors.fasta')!=manifest['donor_database_sha256']:raise ValueError('Donor database changed')
 input_path=derived_manifest.parent/row['input_path'];folder=input_path.parent
 for path,digest in [(input_path,row['input_sha256']),(folder/'protein.a3m',row['A3M_sha256']),(folder/'aligned_donors.json',row['aligned_donors_sha256'])]:
  if sha(path)!=digest:raise ValueError('Derived native input/alignment changed')
 original_path=SOURCE_PANEL.parent/original['input_path']
 if sha(original_path)!=original['input_sha256'] or row['source_input_sha256']!=original['input_sha256']:raise ValueError('Original frozen input changed')
 return {'case_id':case_id,'derived_manifest_sha256':expected_sha256,'source_panel_sha256':SOURCE_PANEL_SHA,'original_input_path':str(original_path),'original_input_sha256':original['input_sha256'],'input_path':str(input_path),'input_sha256':row['input_sha256'],'A3M_sha256':row['A3M_sha256'],'A3M_path':str(folder/'protein.a3m'),'donor_prepared_sha256':manifest['donor_prepared_sha256'],'donor_database_sha256':manifest['donor_database_sha256'],'pairs_sha256':PAIRS_SHA,'split_manifest_sha256':SPLIT_SHA,'training_rows':990,'unique_RT_donors':988,'depth':row['depth']}


def validate_input(path,derived_msa):
 if sha(path)!=derived_msa['input_sha256']:raise ValueError('Wrong actual case input')
 payload=json.loads(path.read_text());original=json.loads(Path(derived_msa['original_input_path']).read_text())
 original['sequences'][0]['protein']['msa']=derived_msa['A3M_path']
 if payload!=original:raise ValueError('Derived input changes more than protein MSA')
 return payload


def prediction_command(input_path,cache,output,settings):
 """Native Boltz2.2.1 CLI; preprocessing uses the upstream hyphenated spelling."""
 return ['predict',str(input_path),'--cache',str(cache),'--out_dir',str(output),'--model','boltz2','--accelerator','gpu','--devices','1','--seed','17','--recycling_steps',str(settings['recycling_steps']),'--sampling_steps',str(settings['sampling_steps']),'--diffusion_samples','1','--max_parallel_samples','1','--step_scale',str(settings['step_scale']),'--num_workers',str(settings['num_workers']),'--preprocessing-threads','1','--output_format','mmcif','--no_kernels']


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=['cache','prepare','predict'],required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--input',type=Path);p.add_argument('--output',type=Path);p.add_argument('--settings',type=Path,default=Path('configs/joint_codesign/boltz_prediction_v1.json'));p.add_argument('--case-id',required=True);p.add_argument('--derived-manifest',type=Path,required=True);p.add_argument('--derived-manifest-sha256',required=True);a=p.parse_args()
 if a.phase=='cache':print(json.dumps(cache_check(a.cache,True)));return
 if a.input is None or a.output is None:p.error('input/output required for case phases')
 derived_msa=msa_identity(a.case_id,a.derived_manifest,a.derived_manifest_sha256)
 payload=validate_input(a.input,derived_msa);settings=json.loads(a.settings.read_text());cache_identity=cache_check(a.cache)
 if sha(a.settings)!='8c592f2023e6e57bf0e21520e86500f50270a90ab91efa5d73439bd2b128e8f9':raise ValueError('Original frozen sampling settings changed')
 if settings['seed']!=17 or settings['diffusion_samples']!=1 or settings['rank']!=0:raise ValueError('Unexpected predeclared seed/sample policy')
 if importlib.metadata.version('boltz')!='2.2.1':raise ValueError('Wrong Boltz package')
 import boltz.main as upstream
 # Only replace the download helper; model, sampling and output code remain untouched.
 def offline_download(cache):
  if Path(cache).resolve()!=a.cache.resolve():raise ValueError('Unexpected downloader cache')
  cache_check(a.cache)
 upstream.download_boltz2=offline_download
 def forbidden_download(*args,**kwargs):raise RuntimeError('Network download is forbidden during inference')
 upstream.urllib.request.urlretrieve=forbidden_download
 source={'boltz.main':sha(upstream.__file__),'offline_runner':sha(__file__)}
 if source['boltz.main']!='b5ded4dac1552af2e079c335d56e64ea580b4d5ca0202a9542385ce3e318c3b3':raise ValueError('Native Boltz source changed')

 result_dir=a.output/f'boltz_results_{a.input.stem}';prepared=a.output/'prepared.json'
 if a.phase=='prepare':
  if a.output.exists():raise ValueError('Case output must be new for CPU preparation')
  a.output.mkdir(parents=True)
  upstream.process_inputs(data=[a.input],out_dir=result_dir,ccd_path=a.cache/'ccd.pkl',mol_dir=a.cache/'mols',msa_server_url='disabled',msa_pairing_strategy='greedy',use_msa_server=False,boltz2=True,preprocessing_threads=1,max_msa_seqs=8192)
  manifest=result_dir/'processed/manifest.json'
  if not manifest.is_file() or len(json.loads(manifest.read_text())['records'])!=1:raise ValueError('Input preprocessing failed or skipped the only case')
  write(prepared,{'input_sha256':sha(a.input),'settings_sha256':sha(a.settings),'cache':cache_identity,'source_sha256':source,'processed_manifest_sha256':sha(manifest),'processed_files':prepared_inventory(result_dir/'processed'),'scope':'CPU only; no checkpoint loaded or GPU requested','derived_msa':derived_msa})
  return
 if a.case_id=='train_a9d3ec82f5a81610':raise ValueError('Preserve original calibration draw; no second prediction for pilot')
 previous=json.loads(prepared.read_text())
 if previous.get('derived_msa')!=derived_msa:raise ValueError('MSA inputs changed after native CPU preparation')
 if previous['input_sha256']!=sha(a.input) or previous['settings_sha256']!=sha(a.settings) or previous['source_sha256']!=source:raise ValueError('Input/settings/source changed after CPU preparation')
 verify_prepared(result_dir/'processed',previous)
 from retro_gan.data import boltz_native_features as audit_module
 gate_path=a.output/'native_msa_gate.json';gate=json.loads(gate_path.read_text())
 if gate.get('status')!='native_protein_MSA_parser_verified' or gate.get('audit_implementation_sha256')!=sha(audit_module.__file__) or gate.get('source_sha256')!=audit_module.NATIVE_SOURCE_SHA or gate.get('prepared_receipt_sha256')!=sha(prepared) or gate.get('input_sha256')!=sha(a.input) or gate.get('case_id')!=a.case_id or gate.get('A3M_sha256')!=derived_msa['A3M_sha256'] or gate.get('query_columns')!=len(payload['sequences'][0]['protein']['sequence']) or gate.get('native_deduplicated_rows',0)<1 or gate.get('RNA_chain_native_MSA_id')!=-1 or not gate.get('all_insertion_deletion_features_match_A3M'):
  raise ValueError('Native fullcase protein MSA loading gate has not passed')
 if sha(result_dir/'processed/msa'/(a.input.stem+'_0.npz'))!=gate['processed_MSA_sha256']:raise ValueError('Native gated MSA changed')
 if (a.output/'execution.json').exists():raise ValueError('Prediction already attempted; use a new reviewed run directory')
 predictions=result_dir/'predictions'/a.input.stem
 if predictions.exists() and any(predictions.glob('*model_0*')):raise ValueError('Existing model output; refusing implicit reuse')
 import torch
 if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('Exactly one visible CUDA GPU required')
 props=torch.cuda.get_device_properties(0)
 if props.total_memory<35_000_000_000:raise ValueError('At least35GB actual GPU memory required')
 torch.set_num_threads(8);torch.cuda.reset_peak_memory_stats();start=time.monotonic()
 command=prediction_command(a.input,a.cache,a.output,settings)
 report={'status':'running','input_sha256':sha(a.input),'settings_sha256':sha(a.settings),'prepared_receipt_sha256':sha(prepared),'cache':cache_identity,'source_sha256':source,'command':command,'gpu':{'name':props.name,'total_bytes':props.total_memory,'uuid':str(props.uuid)},'software':{n:importlib.metadata.version(n) for n in ['boltz','torch','numpy','biopython','rdkit','pytorch-lightning']},'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'seed':17,'sample_rank':0,'precision_configured_by_audited_upstream':'bf16-mixed','precision_runtime_observed':False,'core_model_modified':False,'derived_msa':derived_msa,'condition':'boltz2_train_donor_protein_msa_v1','native_msa_gate_sha256':sha(gate_path)}
 write(a.output/'execution.json',report)
 error=None
 try:
  upstream.cli.main(args=command,standalone_mode=False)
  expected=[predictions/(a.input.stem+'_model_0.cif'),predictions/('confidence_'+a.input.stem+'_model_0.json'),predictions/('plddt_'+a.input.stem+'_model_0.npz')]
  if any(not p.is_file() for p in expected):raise ValueError('Upstream returned without complete rank0 outputs')
  report['artifacts']={str(p.relative_to(a.output)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in expected};report['status']='completed'
 except Exception as exc:error=exc;report['status']='failed';report['error']=repr(exc)
 finally:
  report['elapsed_seconds']=time.monotonic()-start;report['peak_gpu_allocated_bytes']=torch.cuda.max_memory_allocated();report['peak_gpu_reserved_bytes']=torch.cuda.max_memory_reserved();write(a.output/'execution.json',report)
 if error is not None:raise error

if __name__=='__main__':main()
