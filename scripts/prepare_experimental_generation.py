#!/usr/bin/env python3
"""Fixed supplementary generation inventory; no sampling or scientific activation."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from retro_gan.models.joint_diffusion import file_sha, fresh, write_json
from retro_gan.models.joint_benchmark import digest, empty_record, combine, audit_sequence_lengths

PROTOCOL_SHA='83ffd284541e4ae462e0cdeb3da661c597d400f91bfb1f3aff8413a8c81a5304'
MANIFEST_SHA='76340909a3ec5a41bc44b31eb5e66167399449f85270ca87b8736cdafc5ea3aa'
MODELS=['pristine_RFD4','supplementary_adapted_RFD4','released_RFD3NA_with_separately_declared_approved_compute_variant']

def build(protocol,manifest):
    e=protocol['matched_evaluation'];study=protocol['study_id']
    if e['joint_models']!=MODELS or e['seeds']!=[17,23] or study!='experimental_fragments_v1':raise ValueError('Frozen models/seeds changed')
    if e['independent_partner_controls']['models']!=MODELS[:2]:raise ValueError('Independent model domain changed')
    if len(manifest['cases'])!=5:raise ValueError('All five experimental groups required')
    calls=[];pairs=[];native=[];tasks={};duplicates=defaultdict(list)
    for case in manifest['cases']:
        cid=case['case_id'];lengths={c['polymer']:c['length'] for c in case['chains']}
        common={'case_id':cid,'evaluation_group':case['evaluation_group'],'source_partition':case['study_split'],'previously_exposed':True,'rt_length':lengths['protein'],'rna_length':lengths['rna'],'family_is_condition':False}
        for model in MODELS:
            prefix=f'{study}:{model}:{cid}'
            for seed in [17,23]:
                ident=f'{prefix}:joint:{seed}'
                row={**common,'design_id':ident,'attempt_id':ident,'generator':model,'condition':model,'mode':'joint','seed':seed,'independent_refolding_selected':seed==17}
                calls.append(row);pairs.append(row)
                duplicates[(model,lengths['protein'],lengths['rna'],seed)].append(ident)
            if model in MODELS[:2]:
                for pair_seed in [17,23]:
                    components=[]
                    for polymer in ['protein','rna']:
                        seed=int(digest(f'{study}:{model}:{cid}:{pair_seed}:{polymer}')[:8],16)
                        ident=f'{prefix}:independent:{pair_seed}:{polymer}';components.append(ident)
                        calls.append({**common,'design_id':ident,'attempt_id':ident,'generator':model,'condition':model+'_independent','mode':polymer+'_only','seed':seed,'paired_seed':pair_seed,'polymer':polymer})
                    ident=f'{prefix}:independent_pair:{pair_seed}'
                    pairs.append({**common,'design_id':ident,'attempt_id':ident,'generator':model,'condition':model+'_independent','mode':'independent_pair','seed':pair_seed,'component_attempts':components,'independent_refolding_selected':pair_seed==17})
            for seed,other in [(17,23),(23,17)]:
                ident=f'{prefix}:partner_swap:{seed}:{other}'
                pairs.append({**common,'design_id':ident,'attempt_id':ident,'generator':model,'condition':model+'_swapped','mode':'partner_swap','seed':seed,'component_attempts':[f'{prefix}:joint:{seed}',f'{prefix}:joint:{other}'],'independent_refolding_selected':seed==17,'alternative_partner_status':'unmeasured'})
        native.append({**common,'design_id':f'{study}:{cid}:observed_native_fragments','mode':'observed_native_fragments','chains':case['chains'],'independent_refolding_selected':True})
    for row in calls:
        backend='rfd3na' if row['generator']==MODELS[2] else 'rfd4'
        p=row['rt_length'] if row['mode']!='rna_only' else 0;r=row['rna_length'] if row['mode']!='protein_only' else 0
        task=f'{backend}-{p}protein-{r}rna';row['input_task_id']=task
        tasks[task]={'task_id':task,'backend':backend,'protein_length':p,'rna_length':r,'mode':row['mode'],'expected_polymers':{k:v for k,v in [('protein',p),('rna',r)] if v}}
    groups=[{'nominal_key':list(key),'attempt_ids':ids,'interpretation':'Identical nominal stochastic inputs, not independent biological replicates and not a claim of bitwise output equality; all frozen calls retained'} for key,ids in duplicates.items() if len(ids)>1]
    for group in groups:
        for row in calls:
            if row['attempt_id'] in group['attempt_ids']:row['nominal_duplicate_group']=digest(json.dumps(group['nominal_key']))
    refolds=[{'design_id':r['design_id'],'source_kind':'observed_fragments' if r['mode']=='observed_native_fragments' else 'generated_or_derived','prediction_seed':17,'steps':50,'recycles':10,'samples':1,'MSA':False,'templates':False,'coordinates_as_input':False} for r in pairs+native if r.get('independent_refolding_selected')]
    if (len(calls),len(pairs),len(refolds),len(tasks),len(groups))!=(70,80,45,16,6):raise ValueError('Frozen study denominator changed')
    if len({r['attempt_id'] for r in calls})!=70 or len({r['design_id'] for r in pairs})!=80:raise ValueError('Duplicate identifiers')
    return {'study_id':study,'status':'prepared_unactivated_no_sampling','native_calls':calls,'paired_rows':pairs,'observed_controls':native,'refolding_rows':refolds,'input_tasks':list(tasks.values()),'nominal_duplicate_groups':groups,'counts':{'native_calls':70,'joint_calls':30,'monomer_calls':40,'paired_rows':80,'RF3_rows':45,'unique_input_tasks':16,'joint_nominal_keys':24},'selection_binding':None,'parent_activation':None,'RFD3_compute_variant_activation':None}

def prepare_commands(task,python,source,bundle,checkpoint,checkpoint_receipt,root):
    out=Path(root)/task['task_id'];p=task['protein_length'];r=task['rna_length']
    if task['backend']=='rfd4':
        return [[python,'-m','retro_gan.models.joint_benchmark_inputs','--source',source,'--bundle',bundle,'--fixtures','data/structure_reference/joint_parser_templates_v1','--output',str(out),'--protein-length',str(p),'--rna-length',str(r),'--threads','8']]
    return [[python,'-m','retro_gan.models.joint_diffusion','prepare','--mode','joint','--protein-length',str(p),'--rna-length',str(r),'--parser-template','configs/joint_codesign/upstream/AMP.pdb','--output',str(out/'input')],
            [python,'-m','retro_gan.models.joint_diffusion','preflight','--source',source,'--checkpoint',checkpoint,'--checkpoint-receipt',checkpoint_receipt,'--prepared',str(out/'input'),'--output',str(out/'preflight')]]

def index(plan,results):
    if set(results)-{r['attempt_id'] for r in plan['native_calls']}:raise ValueError('Unplanned result')
    native={}
    for row in plan['native_calls']:
        value=results.get(row['attempt_id'])
        if value is not None and any(value.get(k)!=v for k,v in row.items()):raise ValueError('Result identity differs from frozen row')
        if value is not None:
            for key in ['structure','execution_receipt']:
                if value.get(key+'_path') and file_sha(value[key+'_path'])!=value.get(key+'_sha256'):raise ValueError('Result artifact changed')
            if value.get('valid') and not all(value.get(k) for k in ['structure_path','execution_receipt_path']):raise ValueError('Successful native result needs both structure and execution evidence')
        native[row['attempt_id']]=audit_sequence_lengths(value or empty_record(row,'native_attempt_unavailable'))
    pairs=[]
    for row in plan['paired_rows']:
        if row['mode']=='joint':pairs.append(native[row['attempt_id']])
        else:
            a,b=row['component_attempts'];pairs.append(audit_sequence_lengths(combine(row,native.get(a),native.get(b))))
    return {'paired_rows':pairs,'monomer_rows':[native[r['attempt_id']] for r in plan['native_calls'] if r['mode']!='joint'],'fixed_paired_denominator':80,'fixed_monomer_denominator':40,'fixed_refolding_denominator':45}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=Path('configs/joint_codesign/experimental_fragments_v1.json'))
    p.add_argument('--manifest',type=Path,default=Path('data/structure_reference/experimental_fragments_v1_45refolds/manifest.json'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if file_sha(a.protocol)!=PROTOCOL_SHA or file_sha(a.manifest)!=MANIFEST_SHA:raise ValueError('Original supplementary inputs required')
    plan=build(json.loads(a.protocol.read_text()),json.loads(a.manifest.read_text()))
    plan.update(protocol={'path':str(a.protocol),'sha256':PROTOCOL_SHA},manifest={'path':str(a.manifest),'sha256':MANIFEST_SHA},implementation_sha256=file_sha(__file__))
    out=fresh(a.output);write_json(out/'generation_plan.json',plan);write_json(out/'initial_failure_ledger.json',index(plan,{}))
    print(json.dumps(plan['counts']))
if __name__=='__main__':main()
