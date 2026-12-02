"""Deterministic, pre-outcome natural-pair panel for single-sequence structure prediction."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def digest(value):return hashlib.sha256(value.encode()).hexdigest()
def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_panel(rows, max_total_length=768, seed=17):
    families=sorted({r['rna_family'] for r in rows if r.get('rna_family')})
    chosen=[];audit=[]
    for split,limit in [('train',2),('validation',1)]:
        for family in families:
            available=[r for r in rows if r.get('split')==split and r.get('rna_family')==family]
            eligible=[r for r in available if len(r['rt_sequence'])+len(r['rna_sequence'])<=max_total_length]
            eligible.sort(key=lambda r:(digest(f'{seed}:{r["pair_id"]}'),r['pair_id']))
            groups=set();selected=[]
            for row in eligible:
                if not row.get('evaluation_group'):raise ValueError('Missing frozen evaluation group')
                if row['evaluation_group'] in groups:continue
                selected.append(row);groups.add(row['evaluation_group'])
                if len(selected)==limit:break
            chosen.extend(selected)
            audit.append({'split':split,'rna_family':family,'available_pairs':len(available),
                'eligible_pairs':len(eligible),'available_evaluation_groups':len({r['evaluation_group'] for r in eligible}),
                'selected_pair_ids':[r['pair_id'] for r in selected],
                'length_excluded_pair_ids':[r['pair_id'] for r in available if r not in eligible],
                'missing_requested_slots':limit-len(selected)})
    train={r['evaluation_group'] for r in chosen if r['split']=='train'}
    val={r['evaluation_group'] for r in chosen if r['split']=='validation'}
    if train&val:raise ValueError('Frozen train/validation groups overlap')
    if len({r['pair_id'] for r in chosen})!=len(chosen):raise ValueError('Duplicate selected pair')
    return chosen,audit


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs',type=Path,default=Path('data/benchmark/full5518_model_v1/model_pairs.jsonl'))
    p.add_argument('--splits',type=Path,default=Path('data/benchmark/full5518_model_v1/split_manifest.json'))
    p.add_argument('--output',type=Path,default=Path('data/structure_reference/boltz_panel_v1'))
    p.add_argument('--max-total-length',type=int,default=768);p.add_argument('--seed',type=int,default=17);a=p.parse_args(argv)
    if a.output.exists():raise ValueError('Output must be new')
    split=json.loads(a.splits.read_text());rows=[json.loads(x) for x in a.pairs.read_text().splitlines()]
    if split.get('pairs_sha256')!=file_sha(a.pairs):raise ValueError('Frozen pair hash mismatch')
    for row in rows:
        assignment=split['assignments'][row['pair_id']]
        for field in ('split','rt_sha256','rna_sha256','evaluation_group'):
            if row[field]!=assignment[field]:raise ValueError('Frozen assignment mismatch '+field)
    selected,audit=select_panel(rows,a.max_total_length,a.seed)
    a.output.mkdir(parents=True);(a.output/'inputs').mkdir();cases=[]
    for row in selected:
        case_id=row['split']+'_'+digest(row['pair_id'])[:16]
        payload={'version':1,'sequences':[{'protein':{'id':'A','sequence':row['rt_sequence'],'msa':'empty'}},
                {'rna':{'id':'B','sequence':row['rna_sequence'].replace('T','U')}}]}
        path=a.output/'inputs'/(case_id+'.yaml');path.write_text(json.dumps(payload,indent=2)+'\n')
        cases.append({'case_id':case_id,'pair_id':row['pair_id'],'split':row['split'],'evaluation_group':row['evaluation_group'],
            'rna_family':row['rna_family'],'rt_family_id':row.get('rt_family_id'),'rt_sha256':row['rt_sha256'],
            'rna_sha256':row['rna_sha256'],'rt_length':len(row['rt_sequence']),'rna_length':len(row['rna_sequence']),
            'protein_scope':row['protein_scope'],'full_length_known':row['full_length_known'],'rna_scope':row['rna_scope'],
            'input_path':str(path.relative_to(a.output)),'input_sha256':file_sha(path),
            'structure_evidence':'not_yet_predicted; no_experimental_structure_target',
            'prediction_protocol':'Boltz2 single-sequence protein(empty MSA)+RNA; no MSA server; no affinity prediction'})
    (a.output/'selected_pairs.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in selected))
    manifest={'status':'prepared_pending_parent_review_before_prediction','purpose':'small_pseudostructure_feasibility_panel_for_joint_model_adaptation',
        'selection_seed':a.seed,'ranking':'SHA256(str(seed)+colon+pair_id), ascending; first distinct evaluation_group per family',
        'max_total_RT_plus_RNA_length':a.max_total_length,'train_target_per_family':2,'validation_target_per_family':1,
        'source_pairs_sha256':file_sha(a.pairs),'source_split_sha256':file_sha(a.splits),'selected_pairs_sha256':file_sha(a.output/'selected_pairs.jsonl'),
        'counts':{s:sum(r['split']==s for r in cases) for s in ('train','validation')},'family_availability':audit,'cases':cases,
        'selection_uses_prediction_outcomes':False,'old_test_rows_selected':0,
        'scope':'Predicted-complete CDS and CM RNA region. This does not establish complete native precursor boundaries or binding.',
        'split_caveat':'Original validation/test outcomes are exposed; validation is development only. No new independent biological test claim.'}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'counts':manifest['counts'],'output':str(a.output),'missing_slots':sum(r['missing_requested_slots'] for r in audit)},indent=2))

if __name__=='__main__':main()
