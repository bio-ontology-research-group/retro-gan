#!/usr/bin/env python3
"""Dispatch one frozen RF3 case, or assess every planned case after the GPU array."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

WORKER_SHA='cec52ac476e7b08fd4338cc8c087bce33602a526090432cc362c141b2d96ed54'
SETTINGS_SHA='90d7d007ea22f30113774029e47639ed943ea2bc7aa8ff06592beab4fca6e32a'
EXCLUDED_ID='length_a3466609b01fd31f:rfd4_unchanged:joint:17'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def verify_ref(r):
    if sha(r['path'])!=r['sha256']:raise ValueError('Artifact identity changed: '+r['path'])
    return Path(r['path'])

def plan(path,digest):
    if sha(path)!=digest:raise ValueError('Array plan changed')
    p=load(path);ledger=load(verify_ref(p['ledger']));gate=load(verify_ref(p['CPU_ready_report']))
    count=p.get('array_task_count')
    if (type(count) is not int or not 1<=count<=104 or p['fixed_subset_count']!=104 or len(p['cases'])!=count):
        raise ValueError('Fixed panel or declared array denominator changed')
    ids=[r['design_id'] for r in p['cases']]
    if len(set(ids))!=count or EXCLUDED_ID in ids:raise ValueError('Duplicate case or already queued RFD4 draw')
    by_id={r['design_id']:r for r in ledger['cases']};verified={r['design_id']:r for r in gate['verified']}
    if len(ledger['cases'])!=104 or len(by_id)!=104 or len(gate['verified'])!=len(verified):
        raise ValueError('Duplicate or missing ledger/native-gate cases')
    expected={r['design_id'] for r in ledger['cases'] if r['status']=='ready_for_native_CPU_preparation'}
    if set(ids)!=expected or set(ids)!=set(verified):raise ValueError('Array differs from exact declared CPU-qualified cases')
    if ledger['worker']['sha256']!=WORKER_SHA or ledger['settings']['sha256']!=SETTINGS_SHA:raise ValueError('Unreviewed evaluator')
    verify_ref(ledger['worker']);verify_ref(ledger['settings'])
    for r in p['cases']:
        if r['ledger_row']!=by_id[r['design_id']] or r['native_gate']!=verified[r['design_id']]:raise ValueError('Case binding changed')
    return p

def case_identity(case):
    row=case['ledger_row'];gate=case['native_gate'];verify_ref(row['input'])
    prepared=load(verify_ref(gate['prepared']));verify_ref(gate['native_input'])
    command=row['commands']['predict'];output=Path(command[command.index('--output')+1])
    if (Path(gate['prepared']['path'])!=output/'prepared.json' or Path(gate['native_input']['path'])!=output/'input.json'
            or prepared['status']!='CPU_input_gate_passed' or prepared['identity']['input_sha256']!=row['input']['sha256']
            or prepared['identity']['settings_sha256']!=SETTINGS_SHA or prepared['native_input_sha256']!=gate['native_input']['sha256']):
        raise ValueError('Case native preparation identity mismatch')
    if '--reference-structure' in command or '--reference-observed-atoms' in command:raise ValueError('Reference passed to prediction')
    return output,prepared

def completed_execution(output,prepared,prepared_sha):
    execution=load(output/'execution.json')
    if (execution.get('status')!='completed' or execution.get('identity')!=prepared['identity']
            or execution.get('prepared_sha256')!=prepared_sha or execution.get('reference_coordinates_provided_to_model') is not False):
        raise ValueError('Prediction did not complete with the frozen sequence-only input')
    artifacts=execution.get('artifact_hashes',{})
    if not artifacts:raise ValueError('Completed prediction has no artifacts')
    for relative,digest in artifacts.items():
        if Path(relative).is_absolute() or '..' in Path(relative).parts or sha(output/relative)!=digest:raise ValueError('Prediction artifact changed')
    return execution

def predict(a,p):
    if os.environ.get('SLURM_ARRAY_TASK_COUNT') is not None and int(os.environ['SLURM_ARRAY_TASK_COUNT'])!=p['array_task_count']:
        raise ValueError('Submitted Slurm array count differs from reviewed plan')
    if not 0<=a.task<len(p['cases']):raise ValueError('Task outside fixed array')
    case=p['cases'][a.task];output,prepared=case_identity(case)
    if (output/'execution.json').exists():raise ValueError('Scientific attempt already exists; no duplicate draw')
    marker=output/'array_attempt.json';receipt={'status':'running','design_id':case['design_id'],'task':a.task,
        'plan_sha256':a.plan_sha256,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'slurm_array_job_id':os.environ.get('SLURM_ARRAY_JOB_ID'),
        'command':[sys.executable]+case['ledger_row']['commands']['predict'],'started_unix':time.time()}
    with marker.open('x') as handle:json.dump(receipt,handle,indent=2)
    try:
        result=subprocess.run(receipt['command']);receipt['returncode']=result.returncode
        if result.returncode:raise RuntimeError('Native predictor failed with exit '+str(result.returncode))
        e=completed_execution(output,prepared,case['native_gate']['prepared']['sha256'])
        receipt.update(status='completed',execution_sha256=sha(output/'execution.json'),native_elapsed_seconds=e['elapsed_seconds'])
    except Exception as error:
        receipt.update(status='failed',error=repr(error));raise
    finally:receipt['finished_unix']=time.time();write(marker,receipt)

def assess(a,p):
    if a.output.exists():raise ValueError('Assessment output exists; no silent replacement')
    a.output.mkdir(parents=True);report={'status':'running','plan_sha256':a.plan_sha256,'planned_cases':p['array_task_count'],'fixed_subset_denominator':104,'cases':[]}
    write(a.output/'report.json',report)
    for case in p['cases']:
        r={'design_id':case['design_id'],'status':'unassessed'};report['cases'].append(r)
        try:
            output,prepared=case_identity(case);execution=output/'execution.json'
            if not execution.exists():r.update(status='prediction_missing',attempt_exists=(output/'array_attempt.json').exists());continue
            observed=load(execution);r['prediction_status']=observed.get('status')
            if observed.get('status')!='completed':r['status']='prediction_failed_or_incomplete';continue
            completed_execution(output,prepared,case['native_gate']['prepared']['sha256'])
            reference=case['ledger_row']['reference']
            if reference:verify_ref(reference['structure'])
            assessment=output/'assessment.json'
            if assessment.exists():raise ValueError('Unexpected prior assessment; preserve without silently rerunning')
            command=[sys.executable]+case['ledger_row']['commands']['assess']
            result=subprocess.run(command,capture_output=True,text=True)
            (a.output/(str(len(report['cases'])-1)+'.log')).write_text(result.stdout+result.stderr)
            r['returncode']=result.returncode
            if result.returncode:raise RuntimeError('Native CPU assessment failed')
            measured=load(assessment)
            if (measured['status']!='assessed' or measured['identity']!=prepared['identity'] or measured['execution_sha256']!=sha(execution)):
                raise ValueError('Assessment identity mismatch')
            if reference:
                if measured.get('reference_sha256')!=reference['structure']['sha256'] or measured.get('reference_scope')!='generated_scaffold_self_consistency_not_experimental_accuracy':
                    raise ValueError('Joint reference binding mismatch')
            elif 'reference_comparison' in measured:raise ValueError('Nonjoint control unexpectedly received a reference')
            r.update(status='assessed',assessment={'path':str(assessment),'sha256':sha(assessment)},execution_sha256=sha(execution))
        except Exception as error:r.update(status='integrity_or_assessment_failure',error=repr(error))
        finally:write(a.output/'report.json',report)
    report['status']='finished_all_planned_accounted';report['counts']={s:sum(r['status']==s for r in report['cases']) for s in sorted({r['status'] for r in report['cases']})}
    report['interpretation']='Native controls have no experimental target; generated joint RMSD is self-consistency only. All failed/missing cases retained.'
    write(a.output/'report.json',report)

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--phase',choices=['predict','assess'],required=True);q.add_argument('--plan',type=Path,required=True);q.add_argument('--plan-sha256',required=True);q.add_argument('--task',type=int);q.add_argument('--output',type=Path)
    a=q.parse_args();p=plan(a.plan,a.plan_sha256)
    if a.phase=='predict':
        if a.task is None:q.error('--task required')
        predict(a,p)
    else:
        if a.output is None:q.error('--output required')
        assess(a,p)

if __name__=='__main__':main()
