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
SUPPLEMENTARY_LEDGER_SHA='5bc43aeecde57942d3234f8ede51a9bd5af4ed525c38cb0c04ab5949f2dcff24'
SUPPLEMENTARY_MANIFEST_SHA='0abf71165d6a29a717dc523ca32229e3740fa7ccf60f414d43823147978fc116'
SUPPLEMENTARY_PLAN_SHA='766989f49b75a29699a956ad635a2e2b4607da2c25b323b53dcd30e6f16c2259'
SUPPLEMENTARY_ORIGINAL_ARRAY_SHA='10a6526c4a0851362626599cf56bfc93e445e59688995778765ead0cf2e26653'
RF3_CHECKPOINT_SHA='364ef592fd8042a9cf4176d045015190f8322f961ccca38d891b20ca578d3bb0'
RF3_REVISION='1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def verify_ref(r):
    if sha(r['path'])!=r['sha256']:raise ValueError('Artifact identity changed: '+r['path'])
    return Path(r['path'])

def supplementary_cases(ledger, receipt):
    if (ledger['fixed_subset_count'] != 45 or len(ledger['cases']) != 45
            or len({r['design_id'] for r in ledger['cases']}) != 45
            or ledger['generation_plan']['sha256'] != SUPPLEMENTARY_PLAN_SHA
            or ledger['CPU_preparation_count'] != 10):
        raise ValueError('Supplementary ledger differs from the frozen 45-case scope')
    ready = [r for r in ledger['cases'] if r['status'] == 'ready_for_native_CPU_preparation']
    if (receipt['status'] != 'completed' or receipt['manifest']['sha256'] != SUPPLEMENTARY_MANIFEST_SHA
            or len(ready) != 10 or len(receipt['attempts']) != 10
            or [a['design_id'] for a in receipt['attempts']] != [r['design_id'] for r in ready]
            or sum(r['source_kind'] == 'observed_fragments' for r in ready) != 5):
        raise ValueError('Supplementary CPU preparation is incomplete or differs from the approved scope')
    if ledger['worker']['sha256'] != WORKER_SHA or ledger['settings']['sha256'] != SETTINGS_SHA:
        raise ValueError('Unreviewed supplementary evaluator')
    return prediction_cases(ready, receipt['attempts'])


def prediction_cases(ready, attempts):
    cases = []
    for row, attempt in zip(ready, attempts, strict=True):
        prepare = row['commands']['prepare']
        if (attempt['status'] != 'completed' or attempt['returncode'] != 0
                or prepare[-2:] != ['--phase', 'prepare']
                or attempt['command'][1:] != prepare
                or any(arg.startswith('--reference') for arg in prepare)):
            raise ValueError('Supplementary CPU attempt does not match the approved sequence-only command')
        gate = {key: attempt[key] for key in ('prepared', 'native_input')}
        command = prepare[:-1] + ['predict']
        predict_row = dict(row, commands={'predict': command})
        cases.append({'design_id': row['design_id'], 'ledger_row': predict_row, 'native_gate': gate})
    return cases


def supplementary_plan(plan):
    if (plan['array_task_count'] != 10 or plan['fixed_subset_count'] != 45
            or plan['ledger']['sha256'] != SUPPLEMENTARY_LEDGER_SHA):
        raise ValueError('Changed supplementary array scope')
    ledger = load(verify_ref(plan['ledger']))
    receipt = load(verify_ref(plan['CPU_preparation_receipt']))
    if plan['cases'] != supplementary_cases(ledger, receipt):
        raise ValueError('Supplementary array differs from the completed CPU input gate')
    verify_ref(ledger['worker'])
    verify_ref(ledger['settings'])
    return plan


def supplementary_increment_cases(manifest_ref, receipt_ref):
    manifest = load(verify_ref(manifest_ref))
    ledger = load(verify_ref(manifest['ledger']))
    frozen_rows = load(verify_ref(ledger['generation_plan']))['refolding_rows']
    if (ledger['generation_plan']['sha256'] != SUPPLEMENTARY_PLAN_SHA
            or ledger['fixed_subset_count'] != 45 or len(ledger['cases']) != 45
            or len(frozen_rows) != 45
            or any(any(row.get(key) != value for key, value in exact.items())
                   for row, exact in zip(ledger['cases'], frozen_rows, strict=True))):
        raise ValueError('Increment ledger differs from the frozen 45 rows')
    if SUPPLEMENTARY_ORIGINAL_ARRAY_SHA not in {ref['sha256'] for ref in ledger['prior_arrays']}:
        raise ValueError('Original supplementary prediction array must be excluded')
    previous = set()
    allowed = {row['design_id'] for row in frozen_rows}
    for ref in ledger['prior_arrays']:
        earlier = load(verify_ref(ref))
        ids = {row['design_id'] for row in earlier['cases']}
        if (earlier['fixed_subset_count'] != 45 or len(ids) != earlier['array_task_count']
                or len(ids) != len(earlier['cases']) or ids & previous or ids - allowed):
            raise ValueError('Prior supplementary arrays contain duplicate or unfrozen rows')
        previous.update(ids)
    registered = {row['design_id'] for row in ledger['cases'] if row['status'] == 'already_registered_for_prediction'}
    if registered != previous:
        raise ValueError('Previously registered predictions differ from the ledger')
    ready = [row for row in ledger['cases'] if row['status'] == 'ready_for_native_CPU_preparation']
    receipt = load(verify_ref(receipt_ref))
    ready_ids = [row['design_id'] for row in ready]
    if (set(ready_ids) & previous or not ready_ids or ledger['CPU_preparation_count'] != len(ready)
            or receipt['status'] != 'completed' or receipt['manifest'] != manifest_ref
            or [row['design_id'] for row in receipt['attempts']] != ready_ids):
        raise ValueError('Increment does not match its completed CPU preparations')
    if ledger['worker']['sha256'] != WORKER_SHA or ledger['settings']['sha256'] != SETTINGS_SHA:
        raise ValueError('Unreviewed supplementary evaluator')
    verify_ref(ledger['worker'])
    verify_ref(ledger['settings'])
    cases = prediction_cases(ready, receipt['attempts'])
    for case in cases:
        _, prepared = case_identity(case)
        audit_supplementary_input(case, prepared)
    return cases


def build_supplementary_increment(manifest, receipt, output):
    manifest_ref = {'path': str(manifest), 'sha256': sha(manifest)}
    receipt_ref = {'path': str(receipt), 'sha256': sha(receipt)}
    cases = supplementary_increment_cases(manifest_ref, receipt_ref)
    result = {'supplementary_increment': True, 'fixed_subset_count': 45, 'array_task_count': len(cases),
              'manifest': manifest_ref, 'ledger': load(manifest)['ledger'],
              'CPU_preparation_receipt': receipt_ref, 'cases': cases,
              'array_concurrency': 1, 'status': 'proposed_parent_review_required'}
    with output.open('x') as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write('\n')


def audit_supplementary_input(case, prepared):
    row = case['ledger_row']
    spec = load(case['native_gate']['native_input']['path'])
    payload = load(row['input']['path'])
    name = row['commands']['predict'][row['commands']['predict'].index('--name') + 1]
    protein, rna = (entry[polymer]['sequence']
                    for entry, polymer in zip(payload['sequences'], ('protein', 'rna'), strict=True))
    if (payload != {'version': 1, 'sequences': [
                {'protein': {'id': 'A', 'sequence': protein, 'msa': 'empty'}},
                {'rna': {'id': 'B', 'sequence': rna}}]}
            or spec != {'name': name, 'components': [
                {'seq': protein, 'chain_id': 'A'},
                {'seq': rna, 'chain_id': 'B', 'chain_type': 'POLYRIBONUCLEOTIDE'}]}):
        raise ValueError('Supplementary RF3 input differs from the frozen sequences')
    audit = prepared['native_parser_audit']
    identity = prepared['identity']
    expected = {chain: {'sequence': sequence, 'residues': len(sequence),
                        'sha256': hashlib.sha256(sequence.encode()).hexdigest()}
                for chain, sequence in [('A', protein), ('B', rna)]}
    if (audit['chains'] != expected or audit['sequence_only'] is not True
            or audit['templates'] is not False or audit['ground_truth_conformers'] is not False
            or prepared['checkpoint_loaded'] is not False
            or identity['checkpoint_sha256'] != RF3_CHECKPOINT_SHA
            or identity['source']['revision'] != RF3_REVISION
            or identity['source']['wrapper_sha256'] != WORKER_SHA):
        raise ValueError('Supplementary native parser evidence or evaluator identity changed')


def plan(path,digest):
    if sha(path)!=digest:raise ValueError('Array plan changed')
    p=load(path)
    if p.get('supplementary_increment') is True:
        cases = supplementary_increment_cases(p['manifest'], p['CPU_preparation_receipt'])
        if (p['fixed_subset_count'] != 45 or p['array_task_count'] != len(cases) or p['cases'] != cases
                or p['ledger'] != load(verify_ref(p['manifest']))['ledger']):
            raise ValueError('Supplementary increment array differs from the CPU evidence')
        return p
    if p.get('fixed_subset_count') == 45:
        return supplementary_plan(p)
    ledger=load(verify_ref(p['ledger']));gate=load(verify_ref(p['CPU_ready_report']))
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
    if p.get('fixed_subset_count') == 45:
        audit_supplementary_input(case, prepared)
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
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--phase',choices=['predict','assess','build-increment'],required=True);q.add_argument('--plan',type=Path);q.add_argument('--plan-sha256');q.add_argument('--task',type=int);q.add_argument('--output',type=Path)
    q.add_argument('--manifest',type=Path);q.add_argument('--cpu-receipt',type=Path)
    a=q.parse_args()
    if a.phase == 'build-increment':
        if not all((a.manifest, a.cpu_receipt, a.output)):q.error('--manifest, --cpu-receipt and --output required')
        build_supplementary_increment(a.manifest, a.cpu_receipt, a.output)
        return
    if not (a.plan and a.plan_sha256):q.error('--plan and --plan-sha256 required')
    p=plan(a.plan,a.plan_sha256)
    if a.phase=='predict':
        if a.task is None:q.error('--task required')
        predict(a,p)
    else:
        if p.get('fixed_subset_count') == 45:q.error('Supplementary assessment requires its own reference protocol')
        if a.output is None:q.error('--output required')
        assess(a,p)

if __name__=='__main__':main()
