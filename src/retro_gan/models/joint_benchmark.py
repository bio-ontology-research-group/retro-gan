"""Immutable all-attempt plan and failure-preserving joint benchmark index."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

from .joint_diffusion import file_sha, fresh, write_json
from .joint_cascade_policy import LIGANDMPNN_STAGE_POLICY

GENERATORS = {'rfd3na_unchanged', 'rfd4_unchanged', 'rfd4_retron_validation_selected'}
CASCADE_METHOD = 'rfd3na_ligandmpnn'
COMMON_FROZEN_STATUS = 'frozen_common_design_with_explicit_backend_resource_gates'


def require_backend_resource(protocol,backend):
    """A ready backend may proceed without relabeling another backend's failed pilot."""
    if protocol.get('status')!=COMMON_FROZEN_STATUS:
        raise ValueError('Common benchmark design has not been frozen')
    gate=protocol.get('backend_resource_gates',{}).get(backend,{})
    if gate.get('status')!='passed':raise ValueError('Selected backend resource gate is unavailable: '+backend)
    receipts={}
    for name in ('execution','runtime'):
        ref=gate[name];path=Path(ref['path'])
        if not path.is_file() or file_sha(path)!=ref['sha256']:raise ValueError('Backend pilot receipt changed: '+name)
        receipts[name]=json.loads(path.read_text())
    execution=receipts['execution']
    lengths=execution.get('expected_polymers') if backend=='rfd4' else execution.get('case',{}).get('expected_polymers')
    if (execution.get('exit_code')!=0 or execution.get('adapted') is not False
            or execution.get('seed')!=17 or execution.get('samples')!=1
            or lengths!={'protein':585,'rna':129}):
        raise ValueError('Selected backend lacks successful unchanged full-size native pilot')
    module={'rfd4':'joint_rfd4_run.py','rfd3na':'joint_diffusion.py'}.get(backend)
    if module is None or file_sha(Path(__file__).with_name(module))!=gate['project_implementation_sha256']:
        raise ValueError('Backend project implementation changed after resource gate')
    identity=execution.get('release') if backend=='rfd4' else {'source':execution.get('source'),'checkpoint_sha256':execution.get('checkpoint',{}).get('sha256')}
    if identity!=gate['source_identity']:raise ValueError('Backend source/checkpoint differs from frozen pilot')
    if backend=='rfd4' and execution.get('implementation_sha256')!=gate['project_implementation_sha256']:
        raise ValueError('RFD4 pilot used another project implementation')
    runtime=receipts['runtime'];cfg=runtime.get('resolved_inference_config',{})
    if cfg.get('seed')!=17:raise ValueError('Resource pilot runtime seed differs')
    if backend=='rfd4':
        if (runtime.get('full_simulation_calls')!=1 or runtime.get('partial_simulation_calls')!=0
                or cfg.get('num_replicates')!=1 or cfg.get('batch_size')!=1
                or cfg.get('generation',{}).get('args',{}).get('nsteps')!=protocol['rfd4_sampling']['steps']):
            raise ValueError('Resource pilot is not the declared native full-noise RFD4 run')
    elif (cfg.get('diffusion_batch_size')!=1 or cfg.get('n_batches')!=1
            or cfg.get('read_sequence_from_sequence_head') is not False
            or cfg.get('inference_sampler',{}).get('num_timesteps')!=protocol['rfd3na_sampling']['steps']):
        raise ValueError('Resource pilot is not the declared native RFD3 run')
    return gate


def generator_backend(label):
    if label == CASCADE_METHOD:raise ValueError('Downstream protein-redesign stage cannot be run as a diffusion generator')
    if label == 'rfd3na_unchanged':return 'rfd3na'
    if label in {'rfd4_unchanged', 'rfd4_retron_validation_selected'}:return 'rfd4'
    raise ValueError(f'Unknown generator label: {label}')


def digest(text):return hashlib.sha256(text.encode()).hexdigest()


def build_plan(protocol):
    cases=protocol['cases'];models=protocol['models'];seeds=protocol['joint_sample_seeds']
    if len(cases)!=8 or len(models)!=3 or seeds!=[17,23,41,59]:raise ValueError('Reviewed benchmark counts or seeds changed')
    for model in models:generator_backend(model)
    if set(models)!=GENERATORS:raise ValueError('Reviewed generator set changed')
    cascade=protocol.get('downstream_methods',[])
    if cascade not in [[],[CASCADE_METHOD]]:raise ValueError('Unreviewed downstream method')
    if cascade and json.dumps(protocol.get('downstream_stage'),sort_keys=True)!=json.dumps(LIGANDMPNN_STAGE_POLICY,sort_keys=True):
        raise ValueError('Downstream stage pins/settings/counts differ from the reviewed execution policy')
    if len({r['case_id'] for r in cases})!=8 or len({r['evaluation_group'] for r in cases})!=8:
        raise ValueError('Cases must preserve eight independent groups')
    attempts=[];monomers=[]
    for case in cases:
        common={'case_id':case['case_id'],'source_pair_id':case['source_pair_id'],'evaluation_group':case['evaluation_group'],
            'rna_family':case['rna_family_for_stratification_only'],'family_is_condition':False,
            'rt_length':case['protein_length'],'rna_length':case['rna_length'],
            'source_partition':case['source_partition']}
        for model in models:
            prefix=case['case_id']+':'+model
            for seed in seeds:
                identifier=f'{prefix}:joint:{seed}'
                attempts.append({**common,'design_id':identifier,'attempt_id':identifier,'condition':model,
                    'generator':model,'mode':'joint','seed':seed,'independent_refolding_selected':seed==17})
            monomer_ids=[]
            for polymer in ['protein','rna']:
                identifier=f'{prefix}:independent:{polymer}'
                seed=int(digest(f'{case["case_id"]}:{polymer}:17')[:8],16)
                monomers.append({**common,'design_id':identifier,'attempt_id':identifier,'condition':model+'_independent',
                    'generator':model,'mode':polymer+'_only','seed':seed,'polymer':polymer})
                monomer_ids.append(identifier)
            identifier=prefix+':independent_pair'
            attempts.append({**common,'design_id':identifier,'attempt_id':identifier,'condition':model+'_independent',
                'generator':model,'mode':'independent_pair','seed':17,'component_attempts':monomer_ids,'independent_refolding_selected':True})
            identifier=prefix+':partner_swap'
            attempts.append({**common,'design_id':identifier,'attempt_id':identifier,'condition':model+'_swapped',
                'generator':model,'mode':'partner_swap','seed':17,
                'component_attempts':[f'{prefix}:joint:17',f'{prefix}:joint:23'],
                'independent_refolding_selected':True,'alternative_partner_status':'unmeasured'})
        if cascade:
            prefix=case['case_id']+':'+CASCADE_METHOD;raw=case['case_id']+':rfd3na_unchanged'
            stage={'generator':CASCADE_METHOD,'stage':'protein_redesign','diffusion_generator':'rfd3na_unchanged',
                'redesign_seed':LIGANDMPNN_STAGE_POLICY['seed'],'newly_generated_polymers':['protein'],'reused_polymers':['rna']}
            for seed in seeds:
                identifier=f'{prefix}:joint:{seed}'
                attempts.append({**common,**stage,'design_id':identifier,'attempt_id':identifier,'condition':CASCADE_METHOD,
                    'mode':'joint_redesign','seed':seed,'parent_attempt_id':f'{raw}:joint:{seed}',
                    'rna_parent_attempt_id':f'{raw}:joint:{seed}','independent_refolding_selected':seed==17})
            protein_id=f'{prefix}:independent:protein';rna_id=f'{raw}:independent:rna'
            monomers.append({**common,**stage,'reused_polymers':[],'design_id':protein_id,'attempt_id':protein_id,
                'condition':CASCADE_METHOD+'_independent','mode':'protein_only_redesign','polymer':'protein',
                'seed':int(digest(f'{case["case_id"]}:protein:17')[:8],16),'parent_attempt_id':f'{raw}:independent:protein'})
            identifier=prefix+':independent_pair'
            attempts.append({**common,**stage,'design_id':identifier,'attempt_id':identifier,'condition':CASCADE_METHOD+'_independent',
                'mode':'independent_pair','seed':17,'component_attempts':[protein_id,rna_id],
                'rna_parent_attempt_id':rna_id,'independent_refolding_selected':True})
            identifier=prefix+':partner_swap'
            attempts.append({**common,**stage,'design_id':identifier,'attempt_id':identifier,'condition':CASCADE_METHOD+'_swapped',
                'mode':'partner_swap','seed':17,'component_attempts':[f'{prefix}:joint:17',f'{raw}:joint:23'],
                'rna_parent_attempt_id':f'{raw}:joint:23','independent_refolding_selected':True,'alternative_partner_status':'unmeasured'})
        identifier=case['case_id']+':native_genomic_pair'
        attempts.append({**common,'design_id':identifier,'attempt_id':identifier,'condition':'native_genomic_pair',
            'generator':None,'mode':'native_genomic_pair','seed':None,'independent_refolding_selected':True})
    ids=[r['design_id'] for r in attempts+monomers]
    paired_count=200 if cascade else 152;component_count=56 if cascade else 48;refold_count=104 if cascade else 80
    if len(ids)!=len(set(ids)) or len(attempts)!=paired_count or len(monomers)!=component_count:raise ValueError('Attempt denominator mismatch')
    if sum(r['independent_refolding_selected'] for r in attempts)!=refold_count:raise ValueError('Refolding denominator mismatch')
    return {'status':'planned_before_benchmark_sampling','attempts':attempts,'monomer_attempts':monomers,
        'paired_attempt_count':paired_count,'raw_joint_diffusion_attempt_count':96,'raw_monomer_attempt_count':48,
        'monomer_component_count':component_count,'joint_protein_redesign_count':32 if cascade else 0,
        'protein_only_redesign_count':8 if cascade else 0,'fixed_refolding_attempt_count':refold_count,
        'runtime_gate':protocol['resource_gate'],'protocol':protocol}


def plan(args):
    protocol=json.loads(args.protocol.read_text())
    data=build_plan(protocol);data['protocol_sha256']=file_sha(args.protocol)
    out=fresh(args.output);write_json(out/'planned_attempts.json',data)


def empty_record(planned, reason):
    return {**planned,'valid':False,'failure_reasons':[reason],
        'rt_sequence':None,'rna_sequence':None,'rt_sha256':None,'rna_sha256':None,
        'structure_path':None,'structure_sha256':None,'protein_chain':None,'rna_chain':None,
        'protein_residue_offset':None,'rna_residue_offset':None,'execution_receipt_sha256':None}


def audit_sequence_lengths(row):
    """Hash corruption stops indexing; malformed generated lengths remain failed attempts."""
    required={'rt'} if row['mode'] in {'protein_only','protein_only_redesign'} else {'rna'} if row['mode']=='rna_only' else {'rt','rna'}
    for prefix in ['rt','rna']:
        sequence=row.get(prefix+'_sequence')
        if sequence is not None and (not isinstance(sequence,str) or digest(sequence)!=row.get(prefix+'_sha256')):
            raise ValueError('Output sequence/hash disagree')
        observed=None if sequence is None else len(sequence)
        row[prefix+'_observed_length']=observed
        row[prefix+'_length_matches_expected']=None if observed is None else observed==row[prefix+'_length']
        reason=None
        if observed is not None and observed!=row[prefix+'_length']:reason=prefix+'_length_mismatch'
        elif sequence is None and prefix in required:reason=prefix+'_sequence_missing'
        if reason:
            row['valid']=False
            row['failure_reasons']=sorted(set(row.get('failure_reasons',[])+[reason]))
    return row


def combine(planned, protein, rna):
    result=empty_record(planned,'component_attempt_missing_or_invalid')
    result['component_receipts']=[r.get('execution_receipt_sha256') if r else None for r in [protein,rna]]
    # Preserve available sequences even when geometric validity failed; diagnostics retain this distinction.
    for prefix,source in [('rt',protein),('rna',rna)]:
        if source is None:continue
        for suffix in ['sequence','sha256']:result[prefix+'_'+suffix]=source.get(prefix+'_'+suffix)
    if protein and rna and protein.get('valid') and rna.get('valid') and result['rt_sequence'] and result['rna_sequence']:
        result['valid']=True;result['failure_reasons']=[]
    return result


def index(args):
    planned=json.loads(args.planned.read_text());protocol=planned['protocol']
    # Re-derive every ID and component relation; a changed plan cannot silently redefine success.
    expected=build_plan(protocol)
    if planned['attempts']!=expected['attempts'] or planned['monomer_attempts']!=expected['monomer_attempts']:
        raise ValueError('Planned attempts differ from deterministic protocol')
    if file_sha(args.pairs)!=protocol['source_pairs_sha256']:raise ValueError('Frozen native pairs changed')
    pairs={r['pair_id']:r for r in map(json.loads,args.pairs.read_text().splitlines())}
    actual={};raw_record_hashes={}
    allowed={r['design_id']:r for r in planned['attempts']+planned['monomer_attempts']}
    for path in args.records:
        for row in map(json.loads,path.read_text().splitlines()):
            identifier=row['design_id']
            if row.get('planned_attempts_sha256')!=file_sha(args.planned):raise ValueError('Output record belongs to another frozen plan')
            if row.get('execution_receipt_path') and file_sha(Path(row['execution_receipt_path']))!=row.get('execution_receipt_sha256'):
                raise ValueError('Execution receipt changed')
            if identifier not in allowed or identifier in actual:raise ValueError('Duplicate or unplanned output record')
            for key,value in allowed[identifier].items():
                if row.get(key)!=value:raise ValueError(f'Output changed planned metadata: {key}')
            raw_record_hashes[identifier]=digest(json.dumps(row,sort_keys=True,separators=(',',':')))
            audit_sequence_lengths(row)
            if row.get('structure_path') and file_sha(Path(row['structure_path']))!=row.get('structure_sha256'):
                raise ValueError('Output structure changed')
            actual[identifier]=row
    for row in actual.values():
        if row.get('generator')!=CASCADE_METHOD:continue
        parent_id=row.get('parent_attempt_id');parent=actual.get(parent_id)
        if parent is None or not parent.get('valid'):
            row['valid']=False;row['failure_reasons']=sorted(set(row['failure_reasons']+['parent_attempt_missing_or_invalid']))
        elif row.get('parent_record_sha256')!=raw_record_hashes[parent_id]:
            raise ValueError('Protein-redesign output is bound to a different parent record')
        elif row.get('valid'):
            if row.get('source_all_atom_structure_sha256')!=parent.get('structure_sha256'):
                raise ValueError('Protein-redesign scaffold is bound to another source structure')
            if row['mode']=='joint_redesign' and any(row.get(key)!=parent.get(key) for key in ['rna_sequence','rna_sha256']):
                raise ValueError('Protein-redesign stage changed its reused RNA')
    records=[]
    for row in planned['attempts']:
        if row['mode']=='native_genomic_pair':
            source=pairs[row['source_pair_id']]
            case=next(c for c in protocol['cases'] if c['case_id']==row['case_id'])
            if source['evaluation_group']!=case['evaluation_group'] or any(source[k]!=case[k] for k in ['rt_sha256','rna_sha256']):
                raise ValueError('Native control source differs from reviewed case')
            if len(source['rt_sequence'])!=row['rt_length'] or len(source['rna_sequence'])!=row['rna_length']:
                raise ValueError('Native control length mismatch')
            result=empty_record(row,'unfilled_native_control')
            for prefix in ['rt','rna']:
                result[prefix+'_sequence']=source[prefix+'_sequence'];result[prefix+'_sha256']=source[prefix+'_sha256']
            result['valid']=True;result['failure_reasons']=[]
        elif row['mode'] in ['independent_pair','partner_swap']:
            first,second=row['component_attempts'];result=combine(row,actual.get(first),actual.get(second))
        else:result=actual.get(row['design_id'],empty_record(row,'planned_output_missing'))
        records.append(audit_sequence_lengths(result))
    out=fresh(args.output)
    (out/'design_index.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in records))
    monomers=[audit_sequence_lengths(actual.get(r['design_id'],empty_record(r,'planned_output_missing'))) for r in planned['monomer_attempts']]
    (out/'monomer_index.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in monomers))
    write_json(out/'design_index_manifest.json',{'planned_attempts_sha256':file_sha(args.planned),
        'design_index_sha256':file_sha(out/'design_index.jsonl'),'monomer_index_sha256':file_sha(out/'monomer_index.jsonl'),
        'paired_attempts':len(records),'raw_joint_diffusion_attempts':96,'raw_monomer_attempts':48,
        'monomer_components':len(monomers),'joint_protein_redesigns':expected['joint_protein_redesign_count'],
        'protein_only_redesigns':expected['protein_only_redesign_count'],
        'valid_paired_attempts':sum(r['valid'] for r in records),'implementation_sha256':file_sha(Path(__file__))})


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('plan');q.add_argument('--protocol',type=Path,required=True);q.add_argument('--output',type=Path,required=True);q.set_defaults(func=plan)
    q=sub.add_parser('index')
    for name in ['planned','pairs','output']:q.add_argument('--'+name,type=Path,required=True)
    q.add_argument('--records',type=Path,nargs='*',default=[]);q.set_defaults(func=index)
    args=p.parse_args();args.func(args)

if __name__=='__main__':main()
