#!/usr/bin/env python3
"""Prepare, predict, or assess the frozen Boltz2 panel without silent retries."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,data):path.write_text(json.dumps(data,indent=2)+'\n')


def cases(manifest_path,native=False):
    manifest=json.loads(manifest_path.read_text());result=[]
    for row in manifest['cases']:
        if native:
            source=manifest_path.parent/row['case_id']/'native_binary.yaml';expected=row['files']['native_binary.yaml']['sha256']
        else:source=manifest_path.parent/row['input_path'];expected=row['input_sha256']
        if sha(source)!=expected:raise ValueError('Frozen case input checksum mismatch')
        result.append({**row,'source_input':str(source),'source_input_sha256':expected})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['prepare','predict','assess'],required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--native-controls',action='store_true');p.add_argument('--selection',choices=['all','pilot','train','validation'],default='all');p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--settings',type=Path,default=Path('configs/joint_codesign/boltz_prediction_v1.json'));p.add_argument('--quality-policy',type=Path,default=Path('configs/joint_codesign/boltz_quality_filter_v1.json'));a=p.parse_args()
    settings=json.loads(a.settings.read_text());all_cases=cases(a.manifest,a.native_controls)
    chosen=[r for r in all_cases if a.selection=='all' or a.selection=='pilot' and r['case_id']==settings['pilot_case'] or a.selection in ('train','validation') and r.get('split')==a.selection]
    if not chosen:raise ValueError('Empty selected panel')
    identity={'input_manifest_sha256':sha(a.manifest),'settings_sha256':sha(a.settings),'quality_policy_sha256':sha(a.quality_policy),'native_controls':a.native_controls,'source_script_sha256':sha(__file__)}
    a.output.mkdir(parents=True,exist_ok=True);identity_path=a.output/'panel_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:raise ValueError('Panel identity changed')
    if not identity_path.exists():write(identity_path,identity)
    (a.output/'inputs').mkdir(exist_ok=True);(a.output/'cases').mkdir(exist_ok=True)
    worker=Path(__file__).with_name('run_boltz_case.py')
    if a.phase=='prepare':subprocess.run([sys.executable,str(worker),'--phase','cache','--cache',str(a.cache)],check=True)
    outcomes=[];qualified=[]
    for row in chosen:
        case_id=row['case_id'];input_path=a.output/'inputs'/(case_id+'.yaml');folder=a.output/'cases'/case_id
        if input_path.exists():
            if sha(input_path)!=row['source_input_sha256']:raise ValueError('Staged input differs from frozen source')
        elif a.phase=='prepare':shutil.copyfile(row['source_input'],input_path)
        else:raise ValueError('CPU-prepared input missing')
        if a.phase in ('prepare','predict'):
            receipt=folder/('prepared.json' if a.phase=='prepare' else 'execution.json')
            if receipt.exists():
                previous=json.loads(receipt.read_text())
                if previous['input_sha256']!=sha(input_path) or previous['settings_sha256']!=sha(a.settings):raise ValueError('Existing case receipt identity mismatch')
                outcomes.append({'case_id':case_id,'status':'preserved_existing_'+a.phase,'previous_status':previous.get('status')});continue
            if (folder/'failed_process.json').exists() and a.phase=='predict':
                outcomes.append({'case_id':case_id,'status':'preserved_prior_failed_attempt'});continue
            log=a.output/(case_id+'.'+a.phase+'.log')
            command=[sys.executable,str(worker),'--phase',a.phase,'--cache',str(a.cache),'--input',str(input_path),'--output',str(folder),'--settings',str(a.settings)]
            with log.open('w') as handle:proc=subprocess.run(command,stdout=handle,stderr=subprocess.STDOUT)
            outcome={'case_id':case_id,'returncode':proc.returncode,'status':'completed' if proc.returncode==0 else 'failed','phase':a.phase}
            outcomes.append(outcome)
            if proc.returncode:
                folder.mkdir(parents=True,exist_ok=True);write(folder/'failed_process.json',outcome)
                if a.phase=='prepare':raise RuntimeError('CPU preparation failed; preserve failure and stop before further cases')
        else:
            execution=folder/'execution.json';status=json.loads(execution.read_text()) if execution.exists() else {}
            if status.get('status')!='completed':
                outcomes.append({'case_id':case_id,'status':'failed_or_missing_prediction','execution_status':status.get('status'),'split':row.get('split')});continue
            stem=input_path.stem;pred=folder/f'boltz_results_{stem}/predictions/{stem}';structure=pred/(stem+'_model_0.cif');confidence=pred/('confidence_'+stem+'_model_0.json')
            for pth in (structure,confidence):
                if sha(pth)!=status['artifacts'][str(pth.relative_to(folder))]['sha256']:raise ValueError('Prediction artifact changed after execution')
            from retro_gan.evaluation.joint_structure import main as assess
            report_path=folder/'quality_assessment.json'
            if not report_path.exists():
                args=['--structure',str(structure),'--boltz-confidence',str(confidence),'--expected-input',str(input_path),'--policy',str(a.quality_policy),'--output',str(report_path)]
                if a.native_controls:args+=['--reference-observed-atoms',str(a.manifest.parent/case_id/'observed_target_atoms.jsonl')]
                assess(args)
            assessment=json.loads(report_path.read_text())
            if assessment.get('input_structure_sha256')!=sha(structure) or (assessment.get('status')=='assessed' and assessment.get('policy_sha256')!=sha(a.quality_policy)):raise ValueError('Existing assessment identity mismatch')
            passed=assessment.get('status')=='assessed' and assessment.get('quality_gate',{}).get('joint_quality_pass',False)
            record={'case_id':case_id,'pair_id':row.get('pair_id'),'split':row.get('split'),'evaluation_group':row.get('evaluation_group'),'rna_family':row.get('rna_family'),'input_sha256':sha(input_path),'structure_path':str(structure),'structure_sha256':sha(structure),'assessment_path':str(report_path),'assessment_sha256':sha(report_path),'joint_quality_pass':passed,'filter_pass':passed,'filter_receipt_path':str(report_path),'filter_receipt_sha256':sha(report_path),'source_kind':'Boltz2_predicted_pseudo_structure_not_experimental','protein_scope':row.get('protein_scope'),'rna_scope':row.get('rna_scope')}
            outcomes.append(record)
            if passed and not a.native_controls:qualified.append(record)
        write(a.output/(a.phase+'_progress.json'),{'identity':identity,'cases':outcomes})
    summary={'identity':identity,'selection':a.selection,'n_selected':len(chosen),'cases':outcomes,'qualified_counts':{s:sum(x.get('split')==s for x in qualified) for s in ('train','validation')},'all_failures_preserved':True,'thresholds_changed_after_outcomes':False}
    write(a.output/(a.phase+'_'+a.selection+'_summary.json'),summary)
    if a.phase=='assess' and not a.native_controls:
        write(a.output/('qualified_'+a.selection+'_manifest.json'),{'identity':identity,'cases':qualified,'counts':summary['qualified_counts'],'evidence':'confidence_filtered_predicted_pseudo_labels','experimental_transfer_cases_included':False})
    print(json.dumps({'phase':a.phase,'selected':len(chosen),'qualified':summary['qualified_counts']}))

if __name__=='__main__':main()
