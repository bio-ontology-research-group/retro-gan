#!/usr/bin/env python3
"""Thin reviewed-manifest launcher for existing RFD4 prepare/train/select CLIs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from retro_gan.models.joint_diffusion import file_sha
from retro_gan.models.joint_rfd4_training import PROTOCOL,validated_cases
from retro_gan.models.joint_msa_provenance import CONDITION_ID


def checked(ref):
    path=Path(ref['path'])
    if not isinstance(ref.get('sha256'),str) or path.is_symlink() or not path.is_file() or file_sha(path)!=ref['sha256']:
        raise ValueError('Missing or changed reviewed artifact: '+str(path))
    return path


def verify_source(config):
    snapshot=Path(config['source_snapshot']).resolve();inventory=checked(config['refs']['source_inventory'])
    if inventory.resolve()!=snapshot/'SHA256SUMS':raise ValueError('Source inventory outside snapshot')
    files={}
    for line in inventory.read_text().splitlines():
        digest,name=line.split(maxsplit=1);relative=Path(name.lstrip('*'))
        if relative.is_absolute() or '..' in relative.parts or str(relative) in files:raise ValueError('Unsafe/duplicate snapshot entry')
        checked({'path':str(snapshot/relative),'sha256':digest});files[str(relative)]=digest
    required=['scripts/run_rfd4_adaptation_stage.py','src/retro_gan/models/joint_rfd4_training.py',
              'src/retro_gan/models/joint_rfd4_selection.py','src/retro_gan/models/joint_msa_provenance.py']
    if any(name not in files for name in required):raise ValueError('Incomplete adaptation source snapshot')
    actual_python={str(p.relative_to(snapshot)) for p in snapshot.rglob('*.py')}
    if actual_python!={name for name in files if name.endswith('.py')}:
        raise ValueError('Every project Python source must be included in the frozen inventory')
    if Path(__file__).resolve()!=snapshot/required[0]:raise ValueError('Launcher imported outside frozen snapshot')
    import retro_gan.models.joint_rfd4_training as training
    import retro_gan.models.joint_rfd4_selection as selection
    import retro_gan.models.joint_msa_provenance as provenance
    for module,name in [(training,required[1]),(selection,required[2]),(provenance,required[3])]:
        if Path(module.__file__).resolve()!=snapshot/name or file_sha(module.__file__)!=files[name]:
            raise ValueError('Actual adaptation import differs from frozen source')
    if os.environ.get('PYTHONPATH')!=str(snapshot/'src') or os.environ.get('PYTHONNOUSERSITE')!='1':
        raise ValueError('Use only source snapshot PYTHONPATH with user site disabled')


def verify_config(config,phase):
    if config.get('status')!='reviewed_for_execution' or config.get('condition_id')!=CONDITION_ID or config.get('protocol')!=PROTOCOL:
        raise ValueError('Scientific execution requires reviewed qualified-data manifest and unchanged protocol')
    if config.get('trials')!=[{'id':'lr1e-5','learning_rate':1e-5},{'id':'lr3e-5','learning_rate':3e-5}]:
        raise ValueError('Only both predeclared LR trials are allowed')
    refs=config['refs'];qualified=json.loads(checked(refs['qualified_manifest']).read_text())
    derived=json.loads(checked(refs['derived_condition']).read_text())
    pairs=[json.loads(x) for x in checked(refs['pairs']).read_text().splitlines() if x]
    validated_cases(qualified,pairs)
    if (derived.get('status')!='assessment_complete' or derived.get('ready_for_qualification') is not True
            or qualified['identity'].get('condition_id')!=CONDITION_ID
            or qualified['identity'].get('derived_condition_manifest_sha256')!=refs['derived_condition']['sha256']):
        raise ValueError('Qualified set is not the reviewed complete global MSA condition')
    if phase!='prepare':
        prepared=json.loads(checked(refs['prepared_manifest']).read_text())
        if (prepared.get('protocol')!=PROTOCOL or prepared.get('source_manifest_sha256')!=refs['qualified_manifest']['sha256']
                or prepared.get('input_condition_provenance',{}).get('derived_condition_manifest_sha256')!=refs['derived_condition']['sha256']
                or prepared.get('input_condition_provenance',{}).get('condition_id')!=CONDITION_ID):
            raise ValueError('CPU preparation differs from reviewed qualified condition')
        if {c['case_id'] for c in prepared['cases']}!={c['case_id'] for c in qualified['cases']}:
            raise ValueError('CPU preparation omitted qualified cases')
        baseline=json.loads(checked(refs['baseline_execution']).read_text())
        if baseline.get('adapted') is not False or baseline.get('exit_code')!=0 or baseline.get('release')!=prepared['release']:
            raise ValueError('Preserved successful unchanged baseline required')
    return qualified


def command(config,args):
    common=[sys.executable,'-m','retro_gan.models.joint_rfd4_training']
    refs=config['refs'];prepared=Path(refs['prepared_manifest']['path']).parent
    if args.phase=='prepare':
        result=common+['prepare','--source',config['native_source'],'--bundle',config['bundle'],'--output',str(prepared),'--threads','8']
        for flag,key in [('manifest','qualified_manifest'),('derived-condition-manifest','derived_condition'),('pairs','pairs'),
                         ('split-manifest','split_manifest'),('source-panel','source_panel'),('policy','quality_policy')]:
            result+=['--'+flag,str(checked(refs[key]))]
        return result
    if args.phase=='select':
        if len(args.training_receipts or [])!=2 or len(args.training_receipt_sha256 or [])!=2:raise ValueError('Exactly two hash-bound completed trial receipts required')
        receipts=[checked({'path':str(p),'sha256':h}) for p,h in zip(args.training_receipts,args.training_receipt_sha256)]
        return [sys.executable,'-m','retro_gan.models.joint_rfd4_selection','--prepared',str(prepared),
                '--training-receipts',*[str(p) for p in receipts],'--output',str(args.output)]
    trial=next((x for x in config['trials'] if x['id']==args.trial),None)
    if trial is None:raise ValueError('Unknown predeclared trial')
    if args.stage=='pilot':
        if args.trial!='lr1e-5' or args.resume is not None or config['pilot']['max_updates']!=25:raise ValueError('First real pilot is original LR1e-5 through update25 only')
        updates=25
    else:updates=PROTOCOL['max_updates']
    if args.stage=='complete' and (args.trial!='lr3e-5' or args.resume is not None):raise ValueError('Lower LR continues its real pilot; never restart it')
    result=common+['train','--source',config['native_source'],'--bundle',config['bundle'],'--prepared',str(prepared),
                  '--baseline-execution',str(checked(refs['baseline_execution'])),'--lr',str(trial['learning_rate']),
                  '--max-updates',str(updates),'--threads','8','--output',str(args.output)]
    if args.stage=='resume':
        if args.resume is None:raise ValueError('Explicit current-state checkpoint required; no automatic restart')
        receipt=checked({'path':str(args.resume),'sha256':args.resume_sha256});state=json.loads(receipt.read_text())
        if (state.get('learning_rate')!=trial['learning_rate'] or state.get('prepared_manifest_sha256')!=refs['prepared_manifest']['sha256']
                or state.get('protocol')!=PROTOCOL or state.get('resume_supported') is not True
                or state.get('update') not in range(0,200,25)):
            raise ValueError('Resume is not the same trial/data/protocol checkpoint')
        checked({'path':str(receipt.parent/'state.pt'),'sha256':state['state_sha256']})
        result+=['--resume',str(receipt)]
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--manifest-sha256',required=True)
    p.add_argument('--phase',choices=['prepare','train','select'],required=True);p.add_argument('--trial',choices=['lr1e-5','lr3e-5'])
    p.add_argument('--stage',choices=['pilot','complete','resume']);p.add_argument('--output',type=Path)
    p.add_argument('--resume',type=Path);p.add_argument('--resume-sha256');p.add_argument('--training-receipts',type=Path,nargs=2);p.add_argument('--training-receipt-sha256',nargs=2)
    a=p.parse_args();config=json.loads(checked({'path':str(a.manifest),'sha256':a.manifest_sha256}).read_text())
    verify_source(config);verify_config(config,a.phase)
    if Path(sys.executable).resolve()!=Path(config['python']).resolve():raise ValueError('Wrong native runtime interpreter')
    if a.phase=='train' and (a.stage is None or a.output is None):raise ValueError('Training stage/new output required')
    if a.phase=='select' and a.output is None:raise ValueError('New selection output required')
    if a.output is not None and not a.output.resolve().is_relative_to(Path(config['output_root']).resolve()):
        raise ValueError('Stage output must stay inside reviewed adaptation output root')
    if a.phase!='train' and os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Preparation/selection are CPU-only stages')
    result=subprocess.run(command(config,a));raise SystemExit(result.returncode)


if __name__=='__main__':main()
