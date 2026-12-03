"""All-attempt joint protein/RNA sequence diagnostics; never binding validation."""
import argparse
from collections import Counter,defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

from retro_gan.evaluation.generated_rna import (digest,dump,file_hash,read_jsonl,write_jsonl,model_lengths,parse_cm,parse_mmseqs,MM_FIELDS)

from retro_gan.models.joint_rfd4_training import (FROZEN_PAIRS_SHA,FROZEN_SPLIT_SHA,QUALITY_POLICY_SHA,SOURCE_PANEL_SHA,validate_filter_receipt)

HMM_SHA='790369febe47f4ad5981622251e354f58ef01ee8ac0f29740360fb2a2b0e6b0a'


def sequence_check(record,polymer):
    prefix='rt' if polymer=='protein' else 'rna';seq=record.get(prefix+'_sequence')
    alphabet=set('ACDEFGHIKLMNPQRSTVWY' if polymer=='protein' else 'ACGU')
    if not isinstance(seq,str) or not seq:return False,'missing_sequence'
    if set(seq)-alphabet:return False,'noncanonical_alphabet'
    if record.get(prefix+'_sha256')!=digest(seq) or record.get(prefix+'_length')!=len(seq):return False,'sequence_hash_or_length_mismatch'
    return True,None


def validate_index(rows,planned_ids):
    ids=[r.get('design_id') for r in rows]
    if any(not isinstance(i,str) or not i for i in ids) or len(ids)!=len(set(ids)):raise ValueError('Missing/duplicate design IDs')
    if len(planned_ids)!=len(set(planned_ids)) or set(ids)!=set(planned_ids):raise ValueError('Index does not preserve the exact planned attempt set')
    for row in rows:
        if not row.get('condition') or row.get('family_is_condition') is not False:raise ValueError('Missing condition or invalid length-only family contract')
    return rows


def planned_lengths(record,planned):
    result={}
    for prefix in ('rt','rna'):
        expected=planned.get(prefix+'_length')
        if type(expected) is not int or expected<1:raise ValueError('Missing positive frozen planned length')
        sequence=record.get(prefix+'_sequence');actual=len(sequence) if isinstance(sequence,str) else None
        result[prefix]={'planned':expected,'actual':actual,'self_reported':record.get(prefix+'_length'),'matches_plan':actual==expected and record.get(prefix+'_length')==expected,'status':'missing' if actual is None else ('truncated' if actual<expected else 'longer_than_planned' if actual>expected else 'exact_length')}
    return result


def training_case_integrity(case,native,panel_case,receipt,derived_context=None):
    if case.get('filter_pass') is not True or case.get('split') not in ('train','validation'):raise ValueError('Invalid qualified training case')
    if case['split']!=native['split'] or case['evaluation_group']!=native['evaluation_group']:raise ValueError('Qualified case split/group disagrees with frozen pair')
    provenance=None
    if derived_context is not None:
        from retro_gan.models.joint_msa_provenance import verify_qualified_case
        provenance=verify_qualified_case(derived_context,case,receipt)
        panel_case={**panel_case,'input_sha256':provenance['actual_input_sha256']}
    validate_filter_receipt(case,receipt,panel_case,QUALITY_POLICY_SHA)
    return provenance


def reference_condition(manifest,derived_manifest,panel,pairs_path,split_manifest,pairs):
    if derived_manifest is None:
        if manifest['identity'].get('derived_condition_manifest_sha256') or manifest['identity'].get('condition_id'):
            raise ValueError('Derived qualified references require explicit derived-condition manifest')
        return None
    from retro_gan.models.joint_msa_provenance import load_condition,verify_qualified_inventory,CONDITION_ID
    from retro_gan.models.joint_rfd4_training import validated_cases
    cases=validated_cases(manifest,pairs)
    context=load_condition(derived_manifest,panel,pairs_path,split_manifest,pairs)
    if (manifest['identity'].get('derived_condition_manifest_sha256')!=context['manifest_sha256']
            or manifest['identity'].get('condition_id')!=CONDITION_ID):
        raise ValueError('Qualified references do not bind the global derived teacher condition')
    verify_qualified_inventory(context,cases)
    return context


def diversity(rows):
    valid_rt=[r['rt_sequence'] for r in rows if r['searchable']['protein']]
    valid_rna=[r['rna_sequence'] for r in rows if r['searchable']['rna']]
    pairs=[(r['rt_sequence'],r['rna_sequence']) for r in rows if all(r['searchable'].values())]
    result={'attempts':len(rows),'valid_proteins':len(valid_rt),'valid_RNAs':len(valid_rna),'valid_pairs':len(pairs),'unique_proteins':len(set(valid_rt)),'unique_RNAs':len(set(valid_rna)),'unique_pairs':len(set(pairs)),'maximum_pair_multiplicity':max(Counter(pairs).values(),default=0)}
    for polymer,key in [('protein','rt_sequence'),('rna','rna_sequence')]:
        distances=[];by_case=defaultdict(list)
        for row in rows:
            if row['searchable'][polymer]:by_case[row.get('case_id')].append(row[key])
        for seqs in by_case.values():
            for a,b in itertools.combinations(seqs,2):
                if len(a)==len(b):distances.append(sum(x!=y for x,y in zip(a,b))/len(a))
        result[polymer+'_within_case_equal_length_pairs']=len(distances)
        result[polymer+'_mean_position_mismatch_fraction']=sum(distances)/len(distances) if distances else None
    return result


def validate_query_selection(rows,requested):
    ids={r['design_id'] for r in rows}
    if requested is None:return ids
    if not isinstance(requested,list) or not requested or any(not isinstance(i,str) for i in requested) or len(requested)!=len(set(requested)) or not set(requested)<=ids:
        raise ValueError('Profile query selection must contain unique known planned design IDs')
    return set(requested)


def mark_unrequested(row):
    for key in ('CM_any_retron_strict','CM_any_retron_included','CM_source_family_strict_descriptive','RT_profile','partial_sequence_retron_compatible','joint_retron_sequence_compatible','valid_full_length_joint_retron_compatible'):
        row[key]=None
    row['RT_status']=row['CM_status']='not_requested_this_batch'
    row['training_similarity_status']='unavailable_qualified_reference'
    row['training_local_matches']={'protein':None,'rna':None}


def prepare(index,index_manifest,planned,pairs,qualified,panel,models,hmm,output,split_manifest,quality_policy,profiles_only=False,query_design_ids=None,derived_condition_manifest=None):
    if profiles_only and derived_condition_manifest is not None:raise ValueError("Profile-only diagnostics cannot claim a derived training condition")
    if profiles_only and qualified is not None:raise ValueError("Profile-only diagnostics cannot claim a qualified training reference")
    if not profiles_only and query_design_ids is not None:raise ValueError("Subset searches are only supported for explicitly provisional profile diagnostics")
    if output.exists():raise ValueError('Output must be new')
    binding=json.loads(index_manifest.read_text())
    if binding['design_index_sha256']!=file_hash(index) or binding['planned_attempts_sha256']!=file_hash(planned):raise ValueError('Design index/plan binding mismatch')
    planned_rows=json.loads(planned.read_text())['attempts'];rows=validate_index(read_jsonl(index),[r['design_id'] for r in planned_rows])
    plan_by_id={r['design_id']:r for r in planned_rows}
    for row in rows:
        expected=plan_by_id[row['design_id']]
        if any(row.get(k)!=expected[k] for k in ('condition','generator','case_id','seed','source_pair_id') if k in expected):raise ValueError('Attempt metadata differs from frozen plan')
    requested=validate_query_selection(rows,query_design_ids)
    native_panel=json.loads(panel.read_text())
    if file_hash(pairs)!=FROZEN_PAIRS_SHA or file_hash(split_manifest)!=FROZEN_SPLIT_SHA or file_hash(quality_policy)!=QUALITY_POLICY_SHA or file_hash(panel)!=SOURCE_PANEL_SHA:raise ValueError('Frozen training metadata/policy changed')
    assignments=json.loads(split_manifest.read_text())
    if assignments['pairs_sha256']!=FROZEN_PAIRS_SHA or native_panel['source_split_sha256']!=FROZEN_SPLIT_SHA:raise ValueError('Frozen partition binding mismatch')
    training=[];derived_context=None;training_provenance=[]
    if not profiles_only:
        q=json.loads(qualified.read_text())
        if q['identity']['input_manifest_sha256']!=file_hash(panel) or native_panel['source_pairs_sha256']!=file_hash(pairs):raise ValueError('Qualified training source binding mismatch')
        train_ids={r['pair_id'] for r in q['cases'] if r['split']=='train' and r['filter_pass'] is True}
        pair_rows={r['pair_id']:r for r in read_jsonl(pairs)}
        derived_context=reference_condition(q,derived_condition_manifest,panel,pairs,split_manifest,list(pair_rows.values()))
        panel_cases={r['case_id']:r for r in native_panel['cases']};seen=set()
        for case in q['cases']:
            if case['pair_id'] in seen:raise ValueError('Duplicate qualified native pair')
            seen.add(case['pair_id']);native=pair_rows[case['pair_id']];assignment=assignments['assignments'][case['pair_id']]
            if any(native[k]!=assignment[k] for k in assignment):raise ValueError('Pair metadata differs from frozen partition')
            receipt_path=Path(case['filter_receipt_path'])
            if file_hash(receipt_path)!=case['filter_receipt_sha256'] or file_hash(Path(case['structure_path']))!=case['structure_sha256']:raise ValueError('Qualified structure/filter artifact changed')
            provenance=training_case_integrity(case,native,panel_cases[case['case_id']],json.loads(receipt_path.read_text()),derived_context)
            if provenance is not None and case['split']=='train':
                training_provenance.append({'case_id':case['case_id'],'pair_id':case['pair_id'],'split':'train','input_condition_provenance':provenance})
        if not train_ids.issubset(pair_rows):raise ValueError('Qualified training pair missing')
        if any(r.get('filter_pass') is not True for r in q['cases']):raise ValueError('Qualified manifest contains a failing structure')
        training=[pair_rows[i] for i in sorted(train_ids)]
    sources=(index,index_manifest,planned,pairs,qualified,panel,split_manifest,quality_policy,derived_condition_manifest)
    return prepare_rows(rows, plan_by_id, requested, training, models, hmm, output, sources,
                        profiles_only=profiles_only, derived_context=derived_context,
                        training_provenance=training_provenance)


def prepare_rows(rows, plan_by_id, requested, training, models, hmm, output, sources, *,
                 profiles_only=False, derived_context=None, training_provenance=None,
                 training_scope=None, training_similarity_status=None, check_structure=None):
    if output.exists():raise ValueError('Output must be new')
    model_sources=json.loads((Path(__file__).parents[1]/'data/rna_model_sources.json').read_text());cm_files=[r for r in model_sources['files'] if r['path'].endswith('.cm')]
    if len(cm_files)!=21:raise ValueError('Expected21 pinned CMs')
    cm_bytes=[]
    for row in cm_files:
        path=models/row['path']
        if file_hash(path)!=row['sha256']:raise ValueError('CM changed')
        cm_bytes.append(path.read_bytes())
    if file_hash(hmm)!=HMM_SHA:raise ValueError('RT profile changed')
    queries={'protein':{},'rna':{}};targets={'protein':{},'rna':{}}
    for i,row in enumerate(rows):
        row['assessment_id']=f'design_{i:06d}';row['searchable']={};row['sequence_issues']={}
        row['profile_search_requested']=row['design_id'] in requested
        row['planned_length_audit']=planned_lengths(row,plan_by_id[row['design_id']])
        row['full_planned_lengths']=all(v['matches_plan'] for v in row['planned_length_audit'].values())
        for polymer,prefix in [('protein','rt'),('rna','rna')]:
            ok,reason=sequence_check(row,polymer);row['searchable'][polymer]=ok;row['sequence_issues'][polymer]=reason
        if check_structure is not None:
            check_structure(row)
        elif row.get('structure_path'):
            from retro_gan.evaluation.joint_structure import read_atoms,remap_chains,geometry_report
            try:
                structure=Path(row['structure_path'])
                if file_hash(structure)!=row.get('structure_sha256'):raise ValueError('Structure checksum mismatch')
                atoms,_=read_atoms(structure)
                atoms=remap_chains(atoms,row['protein_chain'],row['rna_chain'],row['protein_residue_offset'],row['rna_residue_offset'])
                expected={'A':row.get('rt_sequence'),'B':row.get('rna_sequence')};geometry=geometry_report(atoms,expected)
                for polymer,chain in [('protein','A'),('rna','B')]:
                    if not geometry['chains'][chain]['exact_expected_sequence']:
                        row['searchable'][polymer]=False;row['sequence_issues'][polymer]='structure_sequence_mismatch'
                row['structure_sequence_verification']='independently_checked'
            except (ValueError,KeyError,OSError) as exc:
                row['structure_sequence_verification']='failed';row['structure_sequence_error']=str(exc)
                row['searchable']={'protein':False,'rna':False}
        else:row['structure_sequence_verification']='no_structure_for_this_attempt_or_control'
        for polymer,prefix in [('protein','rt'),('rna','rna')]:
            if row['searchable'][polymer] and row['profile_search_requested']:queries[polymer][row['assessment_id']]=row[prefix+'_sequence']
    for i,row in enumerate(training):
        for polymer,prefix in [('protein','rt'),('rna','rna')]:targets[polymer][f'train_{i:06d}']=row[prefix+'_sequence']
    output.mkdir(parents=True);write_jsonl(output/'records.jsonl',rows);write_jsonl(output/'training_records.jsonl',training)
    for polymer in queries:
        for kind,sequences in [('queries',queries[polymer]),('training',targets[polymer])]:
            with (output/f'{polymer}_{kind}.fasta').open('w') as handle:
                for name,seq in sequences.items():handle.write(f'>{name}\n'+(seq.replace('U','T') if polymer=='rna' else seq)+'\n')
    (output/'retron_models.cm').write_bytes(b'\n'.join(cm_bytes));shutil.copyfile(hmm,output/'retron_RT.hmm')
    lengths=model_lengths(output/'retron_models.cm');bases=sum(len(r['rna_sequence']) for r in rows if r['searchable']['rna']);z=max(10.,2*bases/1e6)
    prepared={'source_files':{str(p):file_hash(p) for p in sources if p is not None},'n_all_planned_attempts':len(rows),'n_actual_adaptation_training_pairs':None if profiles_only else len(training),'training_scope':'unavailable; no qualified adaptation reference supplied' if profiles_only else 'qualified adaptation training only; no validation or broader prior exposure pool','profiles_only':profiles_only,'profile_requested_design_ids':sorted(requested),'profile_requested_attempts':len(requested),'query_lengths':{k:{i:len(s) for i,s in v.items()} for k,v in queries.items()},'target_lengths':{k:{i:len(s) for i,s in v.items()} for k,v in targets.items()},'CM_lengths':lengths,'CM_two_strand_Z_Mb':z,'CM_filter_Z_Mb':max(500.,z),'RT_HMM_Z':sum(r['searchable']['protein'] for r in rows),'RT_pooled_database_scope':'all searchable proteins in this immutable all-attempt index, including rows not requested in this interim batch','RT_HMM_length':209,'RT_reporting_E':10.,'raw_RT_scanner_tier_labels_used':False,'RT_significance_recomputed_at':1e-10,'RT_strict_E':1e-10,'RT_strict_bits':160.,'source_family_match':'descriptive only; family was not supplied to length-only generator','CM_thresholds':'existing strict diagnostic: included,E<=1e-5,modelcoverage>=0.8,nottruncated,forwardstrand','denominator':'all planned paired attempts; invalid and missing rows retained','files':{p.name:file_hash(p) for p in output.iterdir() if p.is_file()}}
    if training_scope is not None:prepared['training_scope']=training_scope
    if training_similarity_status is not None:prepared['training_similarity_status']=training_similarity_status
    if derived_context is not None:
        from retro_gan.models import joint_msa_provenance
        prepared['input_condition_provenance']={'condition_id':joint_msa_provenance.CONDITION_ID,
            'derived_condition_manifest_sha256':derived_context['manifest_sha256'],
            'provenance_adapter_sha256':file_hash(joint_msa_provenance.__file__),
            'training_reference_cases':training_provenance,
            'scope':'Actual qualified TRAIN pairs from one global MSA teacher condition; validation cases verified but excluded from references.'}
    dump(output/'prepared.json',prepared);return prepared


def verify(directory):
    p=json.loads((directory/'prepared.json').read_text())
    for name,digest_ in p['files'].items():
        if file_hash(directory/name)!=digest_:raise ValueError('Prepared diagnostic artifact changed')
    return p


def summarize(directory):
    p=verify(directory);rows=read_jsonl(directory/'records.jsonl');cm=parse_cm(directory/'cmsearch.tbl',p['query_lengths']['rna'],p['CM_lengths']);by_cm=defaultdict(list)
    for hit in cm:by_cm[hit['assessment_id']].append(hit)
    best={}
    for polymer in ('protein','rna'):
        _,best[polymer]=parse_mmseqs(directory/f'{polymer}_training.tsv',p['query_lengths'][polymer],p['target_lengths'][polymer],retain_rows=False)
    hits={};domains=defaultdict(list)
    with (directory/'RT_scan/rt_hits.tsv').open() as handle:
        for row in csv.DictReader(handle,delimiter='\t'):
            name=row['protein_id'];values=[float(row[k]) for k in ('full_sequence_score','full_sequence_evalue')]
            if name not in p['query_lengths']['protein'] or name in hits or not all(math.isfinite(v) for v in values) or values[1]<0 or int(row['sequence_length'])!=p['query_lengths']['protein'][name]:raise ValueError('Invalid RT hit identity/statistics')
            hits[name]=row
    with (directory/'RT_scan/rt_domains.tsv').open() as handle:
        for row in csv.DictReader(handle,delimiter='\t'):
            name=row['protein_id']
            if name not in hits or not 1<=int(row['hmm_from'])<=int(row['hmm_to'])<=209 or not 1<=int(row['target_from'])<=int(row['target_to'])<=p['query_lengths']['protein'][name] or not math.isfinite(float(row['domain_score'])):raise ValueError('Invalid RT domain coordinates/statistics')
            domains[name].append(row)
    groups=defaultdict(list)
    for row in rows:
        name=row['assessment_id'];cms=by_cm[name];hit=hits.get(name)
        group=f"{row['panel_kind']}:{row['condition']}" if p.get('panel_denominators') else row['condition']
        if row.get('profile_search_requested',True) is False:
            mark_unrequested(row);groups[group].append(row);continue
        row['CM_status']='searched' if row['searchable']['rna'] else 'unassessable_sequence'
        row['training_similarity_status']='unavailable_qualified_reference' if p.get('profiles_only') else p.get('training_similarity_status','assessed_against_qualified_training')
        row['CM_any_retron_strict']=any(h['strict_diagnostic'] for h in cms)
        row['CM_any_retron_included']=any(h['included'] for h in cms)
        row['CM_source_family_strict_descriptive']=any(h['strict_diagnostic'] and h['model']==row.get('rna_family') for h in cms) if row.get('rna_family') in p['CM_lengths'] else None
        row['RT_profile']=None
        if hit:
            score=float(hit['full_sequence_score']);evalue=float(hit['full_sequence_evalue']);ds=domains[name]
            top=max(ds,key=lambda d:float(d['domain_score'])) if ds else None
            row['RT_profile']={'score_bits':score,'Evalue':evalue,'spire_score_compatible':score>=160 and evalue<=1e-10,'best_domain_score_bits':float(top['domain_score']) if top else None,'best_domain_HMM_coverage':(int(top['hmm_to'])-int(top['hmm_from'])+1)/209 if top else None,'best_domain_protein_coverage':(int(top['target_to'])-int(top['target_from'])+1)/row['rt_length'] if top else None}
        row['RT_status']='reported_hit' if hit else ('no_reported_hit' if row['searchable']['protein'] else 'unassessable_sequence')
        row['partial_sequence_retron_compatible']=row['CM_any_retron_strict'] and bool(row['RT_profile'] and row['RT_profile']['spire_score_compatible'])
        row['joint_retron_sequence_compatible']=row['partial_sequence_retron_compatible'] and row['full_planned_lengths']
        row['valid_full_length_joint_retron_compatible']=row['joint_retron_sequence_compatible'] and row.get('valid') is True
        row['training_local_matches']={polymer:best[polymer].get(name) for polymer in best}
        groups[group].append(row)
    summary={'prepared_sha256':file_hash(directory/'prepared.json'),'groups':{},'all_attempts':len(rows),'profile_requested_attempts':p.get('profile_requested_attempts',len(rows)),'training_similarity_status':'unavailable_qualified_reference' if p.get('profiles_only') else p.get('training_similarity_status','assessed_against_qualified_training'),'interpretation':'Family/domain sequence diagnostics and reported local training similarity; neither proves binding, function or sequence novelty.'}
    if p.get('panel_denominators'):
        summary.update(panel_denominators=p['panel_denominators'],assessment_scope=p['assessment_scope'])
    for condition,records in groups.items():
        summary['groups'][condition]={**diversity(records),'CM_any_retron_strict':sum(r['CM_any_retron_strict'] is True for r in records),'RT_spire_score_compatible':sum(bool(r['RT_profile'] and r['RT_profile']['spire_score_compatible']) for r in records),'joint_retron_sequence_compatible':sum(r['joint_retron_sequence_compatible'] is True for r in records),'valid_full_length_joint_retron_compatible':sum(r['valid_full_length_joint_retron_compatible'] is True for r in records),'profile_requested_attempts':sum(r.get('profile_search_requested',True) for r in records),'profile_not_requested_attempts':sum(not r.get('profile_search_requested',True) for r in records),'profile_assessed_proteins':sum(r.get('profile_search_requested',True) and r['searchable']['protein'] for r in records),'profile_assessed_RNAs':sum(r.get('profile_search_requested',True) and r['searchable']['rna'] for r in records),'missing_protein_sequences':sum(r['sequence_issues']['protein']=='missing_sequence' for r in records),'missing_RNA_sequences':sum(r['sequence_issues']['rna']=='missing_sequence' for r in records),'planned_length_failures':sum(not r['full_planned_lengths'] for r in records)}
    write_jsonl(directory/'assessed_records.jsonl',rows);write_jsonl(directory/'cm_hits.jsonl',cm);dump(directory/'summary.json',summary);return summary


def run(directory,cmsearch,mmseqs,threads):
    p=verify(directory)
    if (directory/'execution.json').exists():raise ValueError('Attempt already exists')
    commands=[];cm=str(Path(cmsearch).resolve());mm=shutil.which(mmseqs) if not p.get('profiles_only') else None
    import pyhmmer
    if pyhmmer.__version__!='0.12.3':raise ValueError('Expected pinned pyhmmer0.12.3')
    cm_version=subprocess.run([cm,'-h'],check=True,capture_output=True,text=True).stdout.splitlines()[:3]
    if not any('1.1.5' in line for line in cm_version):raise ValueError('Expected Infernal1.1.5')
    if not mm and not p.get('profiles_only'):raise ValueError('MMseqs unavailable')
    if p['query_lengths']['rna']:commands.append(('CM',[cm,'--cpu',str(threads),'-Z',str(p['CM_two_strand_Z_Mb']),'--FZ',str(p['CM_filter_Z_Mb']),'--acc','--noali','-E','10','--incE','0.01','--tblout',str(directory/'cmsearch.tbl'),str(directory/'retron_models.cm'),str(directory/'rna_queries.fasta')]))
    else:(directory/'cmsearch.tbl').write_text('')
    for polymer in ('protein','rna'):
        n=len(p['target_lengths'][polymer]);table=directory/f'{polymer}_training.tsv'
        if not n or not p['query_lengths'][polymer]:table.write_text('');continue
        command=[mm,'easy-search',str(directory/f'{polymer}_queries.fasta'),str(directory/f'{polymer}_training.fasta'),str(table),str(directory/f'{polymer}_work'),'--threads',str(threads),'--search-type','3' if polymer=='rna' else '1','--prefilter-mode','2','--alignment-mode','3','--min-seq-id','0','-c','0','-e','1000000','--max-seqs',str(n),'--max-accept',str(n),'--max-rejected',str(n),'--mask','0','--comp-bias-corr','0','--format-output',','.join(MM_FIELDS),'--remove-tmp-files','1']
        if polymer=='rna':command+=['--strand','2']
        commands.append((polymer,command))
    if p['query_lengths']['protein']:
        scanner=Path(__file__).parents[3]/'scripts/hpc/scan_retron_rt.py'
        commands.append(('RT',[sys.executable,str(scanner),'--fasta',str(directory/'protein_queries.fasta'),'--hmm',str(directory/'retron_RT.hmm'),'--output',str(directory/'RT_scan'),'--cpus',str(threads),'--database-size',str(p['RT_HMM_Z']),'--evalue-cutoff','10']))
    else:
        (directory/'RT_scan').mkdir();(directory/'RT_scan/rt_hits.tsv').write_text('protein_id\n');(directory/'RT_scan/rt_domains.tsv').write_text('protein_id\n')
    report={'status':'running','commands':commands,'cmsearch_sha256':file_hash(cm),'mmseqs_sha256':file_hash(mm) if mm else None,'source_sha256':file_hash(__file__),'prepared_sha256':file_hash(directory/'prepared.json'),'pyhmmer_version':pyhmmer.__version__,'cmsearch_version':cm_version,'mmseqs_version':subprocess.run([mm,'version'],check=True,capture_output=True,text=True).stdout.strip() if mm else None};dump(directory/'execution.json',report)
    try:
        for name,command in commands:
            with (directory/(name+'.log')).open('w') as handle:subprocess.run(command,check=True,stdout=handle,stderr=subprocess.STDOUT)
        report['status']='completed'
    except Exception as e:report.update(status='failed',error=repr(e));raise
    finally:dump(directory/'execution.json',report)
    return summarize(directory)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['prepare','run','parse'],required=True);p.add_argument('--output',type=Path,required=True)
    for name in ('index','index-manifest','planned','pairs','qualified','panel'):p.add_argument('--'+name,type=Path)
    p.add_argument('--derived-condition-manifest',type=Path,help='Reviewed full49 global MSA teacher provenance for qualified training references')
    p.add_argument('--profiles-only',action='store_true',help='Explicit provisional profile/diversity diagnostics; training novelty unavailable')
    p.add_argument('--query-design-ids',type=Path,help='JSON list of requested planned IDs; all index rows remain in reports')
    p.add_argument('--split-manifest',type=Path,default=Path('data/benchmark/full5518_model_v1/split_manifest.json'));p.add_argument('--quality-policy',type=Path,default=Path('configs/joint_codesign/boltz_quality_filter_v1.json'));p.add_argument('--models',type=Path,default=Path('data/reference/rna_models'));p.add_argument('--hmm',type=Path,default=Path('data/reference/general_retron_RT.hmm'));p.add_argument('--cmsearch',default='outputs/tools/infernal-1.1.5/cmsearch');p.add_argument('--mmseqs',default='mmseqs');p.add_argument('--threads',type=int,default=8);a=p.parse_args(argv);directory=a.output.resolve()
    if a.threads<1:p.error('positive threads required')
    if a.stage=='prepare':result=prepare(a.index,a.index_manifest,a.planned,a.pairs,a.qualified,a.panel,a.models,a.hmm,directory,a.split_manifest,a.quality_policy,a.profiles_only,json.loads(a.query_design_ids.read_text()) if a.query_design_ids else None,a.derived_condition_manifest)
    elif a.stage=='run':result=run(directory,a.cmsearch,a.mmseqs,a.threads)
    else:result=summarize(directory)
    print(json.dumps(result))

if __name__=='__main__':main()
