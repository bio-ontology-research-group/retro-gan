#!/usr/bin/env python3
"""Build a versioned all-attempt index and the fixed RF3 sequence-only ledger."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from retro_gan.models import joint_benchmark

PLAN_SHA = '45cbe50a7ce1355ac27b0658041c85310af7859485f3ab7f3dbc4099e4f6a812'
SETTINGS_SHA = '90d7d007ea22f30113774029e47639ed943ea2bc7aa8ff06592beab4fca6e32a'
WORKER_SHA = 'cec52ac476e7b08fd4338cc8c087bce33602a526090432cc362c141b2d96ed54'
HOST_ROOTS = ('/ibex/project/c2014/retro-gan/', '/ibex/scratch/projects/c2014/retro-gan/', '/mnt/data/u/hohndor/retro-gan/')
PREDICTION_ROOT = Path('outputs/joint-rf3-fixed104-predictions-v1')
KNOWN_EXISTING_ID = 'length_a3466609b01fd31f:rfd4_unchanged:joint:17'
ARTIFACT_KEYS = ('structure_path', 'execution_receipt_path', 'dispatch_receipt_path', 'source_all_atom_structure_path')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ref(path):return {'path':str(path),'sha256':sha(path)}
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
def load(path):return json.loads(Path(path).read_text())

def relative_artifact(value):
    for prefix in HOST_ROOTS:
        if value.startswith(prefix):value=value[len(prefix):];break
    p=Path(value)
    if p.is_absolute() or '..' in p.parts:raise ValueError('Unrecognized or unsafe artifact path')
    return str(p)

def portable_record(row):
    """Only explicit host-root relocation; existing portable parent stays identical."""
    out=copy.deepcopy(row);changes={}
    for key in ARTIFACT_KEYS:
        value=row.get(key)
        if value:
            target=relative_artifact(value)
            if target!=value:changes[key]={'original':value,'derived':target};out[key]=target
    return out,changes

def selected_rows(plan,rows):
    expected=joint_benchmark.build_plan(plan['protocol'])
    if any(plan[k]!=expected[k] for k in ('attempts','monomer_attempts')):raise ValueError('Changed deterministic plan')
    ids=[r['design_id'] for r in rows]
    if len(ids)!=len(set(ids)) or set(ids)!={r['design_id'] for r in plan['attempts']}:raise ValueError('Index missing/duplicate/unplanned IDs')
    selected={r['design_id'] for r in plan['attempts'] if r.get('independent_refolding_selected') is True}
    if len(selected)!=104 or plan['fixed_refolding_attempt_count']!=104:raise ValueError('Changed fixed104 membership')
    by_id={r['design_id']:r for r in rows}
    return [by_id[r['design_id']] for r in plan['attempts'] if r['design_id'] in selected]

def sequence_payload(row):
    failures=[]
    for prefix,alphabet in [('rt',set('ACDEFGHIKLMNPQRSTVWY')),('rna',set('ACGU'))]:
        seq=row.get(prefix+'_sequence')
        if not seq:failures.append(prefix+'_sequence_missing');continue
        if hashlib.sha256(seq.encode()).hexdigest()!=row[prefix+'_sha256']:raise ValueError('Corrupt sequence hash')
        if len(seq)!=row[prefix+'_length']:failures.append(prefix+'_length_mismatch')
        if set(seq)-alphabet:failures.append(prefix+'_noncanonical_sequence')
    if failures:return None,failures
    return {'version':1,'sequences':[{'protein':{'id':'A','sequence':row['rt_sequence'],'msa':'empty'}},{'rna':{'id':'B','sequence':row['rna_sequence']}}]},[]

def reference_for(row):
    if row['mode'] not in ('joint','joint_redesign') or not row.get('structure_path'):return None
    path=row['structure_path']
    if sha(path)!=row['structure_sha256']:raise ValueError('Joint reference hash changed')
    return {'structure':ref(path),'protein_chain':row['protein_chain'],'rna_chain':row['rna_chain'],
            'protein_offset':row['protein_residue_offset'],'rna_offset':row['rna_residue_offset'],
            'scope':'generated_scaffold_self_consistency_only_not_experimental_accuracy'}

def verify_reuse(reuse,row,payload):
    if reuse['design_id']!=row['design_id']:raise ValueError('Reused prediction belongs to another design')
    for key in ('input','prepared','launch_receipt'):
        if sha(reuse[key]['path'])!=reuse[key]['sha256']:raise ValueError('Reused prediction reference changed')
    if load(reuse['input']['path'])!=payload:raise ValueError('Reused prediction input sequences differ')
    prepared=load(reuse['prepared']['path'])
    if (prepared['identity']['input_sha256']!=reuse['input']['sha256'] or prepared['identity']['settings_sha256']!=SETTINGS_SHA
            or prepared['status']!='CPU_input_gate_passed'):raise ValueError('Reused prediction preparation differs')
    if Path(reuse['prepared']['path']).parent!=Path(reuse['output']):raise ValueError('Reused output root differs from preparation')
    launch=load(reuse['launch_receipt']['path'])
    # Preserve the full reviewed launch receipt, not a new inferred job identity.
    kind=reuse.get('launch_kind','single')
    if kind=='fixed_array':
        verify_array_reuse(reuse,row,launch)
    elif kind=='single':
        if (launch.get('design_id')!=row['design_id'] or launch.get('prepared_sha256')!=reuse['prepared']['sha256']
                or launch.get('settings_sha256')!=SETTINGS_SHA or launch.get('wrapper_sha256')!=WORKER_SHA
                or launch.get('GPU_job_id')!=reuse['GPU_job_id'] or launch.get('new_RF3_samples')!=1
                or launch.get('reference_coordinates_only_during_CPU_assessment') is not True):
            raise ValueError('Reused launch does not bind this exact prepared single-sample prediction')
    else:raise ValueError('Unknown existing-prediction launch kind')
    return copy.deepcopy(reuse)

def verify_array_reuse(reuse,row,launch):
    reference=reuse['array_plan']
    if sha(reference['path'])!=reference['sha256']:raise ValueError('Reused array plan changed')
    array=load(reference['path']);cases=array['cases'];task=reuse['array_task_id']
    if (type(task) is not int or not 0<=task<len(cases) or len({c['design_id'] for c in cases})!=len(cases)
            or cases[task]['design_id']!=row['design_id']):raise ValueError('Reused array task/design mismatch')
    if (launch.get('status')!='both_jobs_submitted_dependency_verified' or launch.get('plan_sha256')!=reference['sha256']
            or launch.get('GPU_job_id')!=reuse['GPU_job_id'] or launch.get('CPU_job_id')!=reuse['CPU_job_id']
            or launch.get('new_predictions')!=len(cases) or launch.get('scientific_settings_unchanged') is not True
            or launch.get('retries_or_quality_selection') is not False):raise ValueError('Reused array launch identity/budget mismatch')
    if (array.get('source_plan_sha256')!=PLAN_SHA or array.get('fixed_subset_count')!=104
            or array.get('samples_per_case')!=1 or array.get('quality_selection_or_retry') is not False
            or array.get('joint_reference_only_in_CPU_assessment') is not True):raise ValueError('Reused array protocol differs')
    for key,expected in [('native_worker',WORKER_SHA),('settings',SETTINGS_SHA)]:
        r=array[key]
        if r['sha256']!=expected or sha(r['path'])!=expected:raise ValueError('Reused array evaluator changed')
    case=cases[task];old=case['ledger_row'];gate=case['native_gate'];command=old['commands']['predict']
    if (old['design_id']!=row['design_id'] or old['input']!=reuse['input'] or gate['prepared']!=reuse['prepared']
            or old['sequence_hashes']!={key:row.get(key+'_sha256') for key in ('rt','rna')}
            or command[command.index('--output')+1]!=reuse['output']
            or '--reference-structure' in command or '--reference-observed-atoms' in command):
        raise ValueError('Reused array native case/input differs')
    if sha(gate['native_input']['path'])!=gate['native_input']['sha256']:
        raise ValueError('Reused native input changed')
    prepared=load(reuse['prepared']['path'])
    if prepared['native_input_sha256']!=gate['native_input']['sha256']:
        raise ValueError('Reused preparation does not bind native array input')


def require_existing_registration(identifier, payload, registry, output):
    if payload is not None and identifier not in registry and (identifier==KNOWN_EXISTING_ID or output.exists()):
        raise ValueError('Existing fixed design requires explicit reuse registration; no second draw')


def commands(worker,settings,source,bundle,inp,out,name,reference):
    base=[str(worker),'--source',str(source),'--bundle',str(bundle),'--input',str(inp),'--output',str(out),'--name',name,'--settings',str(settings)]
    result={phase:base+['--phase',phase] for phase in ('prepare','predict','assess')}
    if reference:
        result['assess']+=['--reference-structure',reference['structure']['path'],'--reference-protein-chain',reference['protein_chain'],
                          '--reference-rna-chain',reference['rna_chain'],'--reference-protein-offset',str(reference['protein_offset']),
                          '--reference-rna-offset',str(reference['rna_offset'])]
    return result

def build(a):
    if a.output.exists():raise ValueError('New version directory required; never overwrite earlier ledger')
    if sha(a.planned)!=PLAN_SHA or sha(a.settings)!=SETTINGS_SHA or sha(a.worker)!=WORKER_SHA:raise ValueError('Frozen plan/evaluator/settings changed')
    plan=load(a.planned);a.output.mkdir(parents=True);(a.output/'records').mkdir();(a.output/'inputs').mkdir()
    derived=[];relocations=[]
    for i,path in enumerate(a.records):
        rows=[json.loads(x) for x in path.read_text().splitlines() if x];converted=[];changes=[]
        for row in rows:
            portable,changed=portable_record(row);converted.append(portable)
            changes.append({'design_id':row['design_id'],'original_canonical_sha256':joint_benchmark.digest(json.dumps(row,sort_keys=True,separators=(',',':'))),
                            'derived_canonical_sha256':joint_benchmark.digest(json.dumps(portable,sort_keys=True,separators=(',',':'))),'changed_paths':changed})
        target=a.output/'records'/f'{i:03d}.jsonl'
        if not any(c['changed_paths'] for c in changes):target.write_bytes(path.read_bytes())
        else:target.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in converted))
        derived.append(target);relocations.append({'original':ref(path),'derived':ref(target),'records':changes})
    joint_benchmark.index(SimpleNamespace(planned=a.planned,pairs=a.pairs,records=derived,output=a.output/'index'))
    rows=[json.loads(x) for x in (a.output/'index/design_index.jsonl').read_text().splitlines()]
    selected=selected_rows(plan,rows);registry=load(a.reuse) if a.reuse else {'attempts':[]};reuse={}
    for item in registry['attempts']:
        if item['design_id'] in reuse:raise ValueError('Duplicate reused prediction')
        reuse[item['design_id']]=item
    if set(reuse)-{r['design_id'] for r in selected}:raise ValueError('Reuse outside fixed subset')
    ledger=[]
    for row in selected:
        identifier=row['design_id'];name='refold_'+hashlib.sha256(identifier.encode()).hexdigest()[:20]
        payload,reasons=sequence_payload(row);out=PREDICTION_ROOT/name
        require_existing_registration(identifier,payload,reuse,out)
        entry={'design_id':identifier,'case_id':row['case_id'],'evaluation_group':row['evaluation_group'],
            'condition':row['condition'],'mode':row['mode'],'source_valid':row['valid'],'source_failure_reasons':row.get('failure_reasons',[]),
            'sequence_hashes':{k:row.get(k+'_sha256') for k in ('rt','rna')},'status':'unavailable_sequences','unavailable_reasons':reasons,
            'input':None,'commands':None,'reference':None,'reused_prediction':None}
        if payload is not None:
            inp=a.output/'inputs'/f'{name}.json';write(inp,payload);entry['input']=ref(inp);entry['reference']=reference_for(row)
            if identifier in reuse:
                entry['reused_prediction']=verify_reuse(reuse[identifier],row,payload);entry['status']='existing_prediction_registered_no_new_attempt'
            else:
                entry['status']='ready_for_native_CPU_preparation'
                entry['commands']=commands(a.worker,a.settings,a.source,a.bundle,inp,out,name,entry['reference'])
        elif identifier in reuse:raise ValueError('Reused prediction has unavailable current sequences')
        ledger.append(entry)
    path=a.output/'refold_ledger.json';write(path,{'planned_attempts':ref(a.planned),'design_index_manifest':ref(a.output/'index/design_index_manifest.json'),
        'worker':ref(a.worker),'settings':ref(a.settings),'cases':ledger,'fixed_subset_count':104,'quality_selection':False,
        'reference_policy':'Only actual joint/joint-redesign scaffolds get assessment-only geometry comparisons; other pairs have no joint orientation reference.'})
    write(a.output/'manifest.json',{'status':'partial_all_attempt_index_and_fixed_refold_ledger_prepared_no_inference','planned':ref(a.planned),
        'pairs':ref(a.pairs),'ledger':ref(path),'index_manifest':ref(a.output/'index/design_index_manifest.json'),'relocations':relocations,
        'lineage_evidence':[ref(p) for p in a.lineage_evidence],'reuse_registry':ref(a.reuse) if a.reuse else None,
        'implementation':ref(Path(__file__)),'index_implementation':ref(Path(joint_benchmark.__file__)),
        'counts':{state:sum(r['status']==state for r in ledger) for state in sorted({r['status'] for r in ledger})},
        'limitations':['Missing and failed draws remain in the fixed denominator.','Native genomic controls have no experimental structural target.','RF3 retron calibration was poor; refolding is a diagnostic, not binding evidence.']})
    print(json.dumps(load(a.output/'manifest.json')['counts']))

def prepare(a):
    manifest=load(a.manifest)
    if sha(__file__)!=manifest['implementation']['sha256']:raise ValueError('Preparer implementation changed')
    if sha(a.manifest)!=a.manifest_sha256:raise ValueError('Preparation manifest changed')
    ledger_ref=manifest['ledger']
    if sha(ledger_ref['path'])!=ledger_ref['sha256']:raise ValueError('Ledger changed')
    ledger=load(ledger_ref['path'])
    if sha(ledger['worker']['path'])!=WORKER_SHA or sha(ledger['settings']['path'])!=SETTINGS_SHA:raise ValueError('Evaluator changed')
    if a.receipt.exists():raise ValueError('CPU preparation already attempted; retain failures, no silent retry')
    receipt={'status':'running','manifest':ref(a.manifest),'attempts':[]};write(a.receipt,receipt)
    for row in ledger['cases']:
        if row['status']!='ready_for_native_CPU_preparation':continue
        if sha(row['input']['path'])!=row['input']['sha256']:raise ValueError('Sequence input changed')
        result={'design_id':row['design_id'],'status':'running','command':[sys.executable]+row['commands']['prepare']}
        receipt['attempts'].append(result);write(a.receipt,receipt)
        proc=subprocess.run(result['command'],capture_output=True,text=True)
        result.update(status='completed' if proc.returncode==0 else 'failed',returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr)
        if proc.returncode==0:
            try:
                command=row['commands']['prepare'];out=Path(command[command.index('--output')+1]);prepared=load(out/'prepared.json')
                if (prepared['status']!='CPU_input_gate_passed' or prepared['identity']['input_sha256']!=row['input']['sha256']
                        or prepared['identity']['settings_sha256']!=SETTINGS_SHA or prepared['native_input_sha256']!=sha(out/'input.json')):
                    raise ValueError('Native preparation identity mismatch')
                result.update(prepared=ref(out/'prepared.json'),native_input=ref(out/'input.json'))
            except (OSError,ValueError,KeyError) as error:result.update(status='failed',audit_error=str(error))
        write(a.receipt,receipt)
    receipt['status']='completed_with_failures' if any(r['status']=='failed' for r in receipt['attempts']) else 'completed';write(a.receipt,receipt)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='phase',required=True)
    b=sub.add_parser('build');b.set_defaults(func=build)
    for name in ('planned','pairs','output','worker','settings','source','bundle'):b.add_argument('--'+name,type=Path,required=True)
    b.add_argument('--records',type=Path,nargs='+',required=True);b.add_argument('--lineage-evidence',type=Path,nargs='*',default=[]);b.add_argument('--reuse',type=Path)
    c=sub.add_parser('prepare');c.set_defaults(func=prepare);c.add_argument('--manifest',type=Path,required=True);c.add_argument('--manifest-sha256',required=True);c.add_argument('--receipt',type=Path,required=True)
    a=p.parse_args();a.func(a)

if __name__=='__main__':main()
