#!/usr/bin/env python3
"""CPU-only preparation of all16 frozen length/mode inputs; never samples a model."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from prepare_experimental_generation import build,prepare_commands,PROTOCOL_SHA,MANIFEST_SHA
from retro_gan.models.joint_diffusion import file_sha,fresh,write_json

def read(p):return json.loads(Path(p).read_text())
def checked(ref):
    p=Path(ref['path'])
    if not p.is_file() or file_sha(p)!=ref['sha256']:raise ValueError('Changed CPU preparation input: '+str(p))
    return p

def verify_receipt(task,path):
    receipt=read(path)
    if receipt.get('status')!='passed':raise ValueError('Native input gate did not pass')
    if task['backend']=='rfd3na':
        if (receipt.get('native_polymer_residues')!=task['expected_polymers'] or receipt.get('fixed_coordinate_atoms')!=0 or receipt.get('fixed_sequence_atoms')!=0 or receipt.get('fixture_atoms_retained')!=0):raise ValueError('RFD3 native masks/counts/fixture exclusion failed')
    else:
        if receipt.get('expected_polymers')!=task['expected_polymers']:raise ValueError('RFD4 native polymer counts changed')
        audits=receipt.get('invariance_audit',{}).get('encoder_invariance',{})
        if set(audits)!={'conditioning','sequence_representation','pair_representation'} or any(a.get('exactly_equal') is not True or a.get('max_absolute_difference')!=0 for a in audits.values()):raise ValueError('RFD4 three-encoder invariance gate failed')
    return receipt

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True);parser.add_argument('--config-sha256',required=True);a=parser.parse_args()
    if file_sha(a.config)!=a.config_sha256:raise ValueError('CPU config changed')
    cfg=read(a.config)
    if cfg.get('status')!='parent_approved_supplementary_CPU_input_preparation':raise ValueError('Explicit CPU-only preparation approval required')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('GPU visibility must be empty')
    snapshot=Path(cfg['snapshot']).resolve();manifest=checked(cfg['snapshot_manifest'])
    for line in manifest.read_text().splitlines():
        sha,name=line.split(None,1);p=snapshot/name
        if not p.is_file() or file_sha(p)!=sha:raise ValueError('CPU snapshot changed')
    if Path(__file__).resolve()!=snapshot/'scripts/prepare_experimental_generation_inputs.py':raise ValueError('Immutable CPU runner required')
    for ref in cfg['input_files']:checked(ref)
    plan_path=checked(cfg['generation_plan']);plan=read(plan_path)
    protocol=checked(plan['protocol']);observed=checked(plan['manifest'])
    if file_sha(protocol)!=PROTOCOL_SHA or file_sha(observed)!=MANIFEST_SHA:raise ValueError('Frozen supplementary scientific inputs changed')
    expected=build(read(protocol),read(observed))
    if any(plan[k]!=expected[k] for k in ['native_calls','paired_rows','input_tasks','refolding_rows']):raise ValueError('Deterministic native input mapping changed')
    out=fresh(cfg['output']);results=[];env=dict(os.environ,PYTHONPATH=str(snapshot/'src'),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
    for task in plan['input_tasks']:
        root=fresh(out/'attempts'/task['task_id']);backend=cfg['backends'][task['backend']]
        commands=prepare_commands(task,backend['python'],backend['source'],backend.get('bundle',''),backend.get('checkpoint',''),backend.get('checkpoint_receipt',''),str(out/'inputs'))
        result={'task':task,'commands':commands,'status':'started','started_monotonic':time.monotonic()};write_json(root/'attempt.json',result)
        try:
            for index,command in enumerate(commands):
                with (root/f'native-{index}.log').open('w') as log:
                    completed=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                if completed.returncode:raise RuntimeError(f'Native command {index} exited {completed.returncode}')
            prepared=out/'inputs'/task['task_id'];receipt_path=prepared/('receipt.json' if task['backend']=='rfd4' else 'preflight/receipt.json')
            verify_receipt(task,receipt_path)
            result.update(status='passed',prepared=str(prepared if task['backend']=='rfd4' else prepared/'input'),receipt={'path':str(receipt_path),'sha256':file_sha(receipt_path)})
        except Exception as exc:result.update(status='failed_native_input_gate',error=repr(exc))
        result['elapsed_seconds']=time.monotonic()-result['started_monotonic'];write_json(root/'attempt.json',result);results.append(result)
        write_json(out/'summary.json',{'expected_tasks':16,'completed_tasks':len(results),'passed_tasks':sum(r['status']=='passed' for r in results),'sampling_executed':False,'tasks':results})
    if len(results)!=16 or any(r['status']!='passed' for r in results):raise RuntimeError('Not all16 native input gates passed; failures retained')
    write_json(out/'artifact_hashes.json',{str(p.relative_to(out)):file_sha(p) for p in out.rglob('*') if p.is_file()})
if __name__=='__main__':main()
