"""Descriptive changes from hidden parser fixtures and native length-source sequences."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path

from retro_gan.models.joint_diffusion import AA,RNA,file_sha,fresh,write_json
from retro_gan.models.joint_benchmark import build_plan,digest,CASCADE_METHOD
from retro_gan.models.joint_benchmark_inputs import fixture_lines


def compare_sequence(sequence,reference,polymer):
    result={'reference_sha256':digest(reference),'reference_length':len(reference),
        'observed_length':len(sequence) if isinstance(sequence,str) else None,
        'exact_sequence_match':False,'positional_identity_fraction':None,
        'matching_positions':None,'changed_positions':None}
    if not isinstance(sequence,str) or not sequence:
        return {**result,'status':'missing_sequence'}
    alphabet=set(AA.values()) if polymer=='protein' else set(RNA.values())
    if set(sequence)-alphabet:return {**result,'status':'noncanonical_sequence'}
    if len(sequence)!=len(reference):
        return {**result,'status':'length_mismatch','length_difference':len(sequence)-len(reference)}
    same=sum(a==b for a,b in zip(sequence,reference))
    return {**result,'status':'equal_length_positional_comparison','exact_sequence_match':sequence==reference,
        'matching_positions':same,'changed_positions':len(reference)-same,
        'positional_identity_fraction':same/len(reference),'length_difference':0}


def fixture_sequences(directory,case):
    lines,provenance=fixture_lines(directory,{'protein':case['protein_length'],'rna':case['rna_length']})
    residues={}
    for line in lines:
        key=(line[21],int(line[22:26]));name=line[17:20].strip()
        if key in residues and residues[key]!=name:raise ValueError('Conflicting physical fixture residue identity')
        residues[key]=name
    protein=''.join(AA[name] for (chain,_),name in residues.items() if chain=='A')
    rna=''.join(RNA[name] for (chain,_),name in residues.items() if chain=='B')
    if len(protein)!=case['protein_length'] or len(rna)!=case['rna_length']:raise ValueError('Physical fixture sequence length mismatch')
    return {'protein':protein,'rna':rna},provenance


def evaluate(args):
    binding=json.loads(args.index_manifest.read_text());plan=json.loads(args.planned.read_text())
    if binding['design_index_sha256']!=file_sha(args.index) or binding['planned_attempts_sha256']!=file_sha(args.planned):
        raise ValueError('Index/plan checksum mismatch')
    protocol=plan['protocol'];expected=build_plan(protocol)
    if plan['attempts']!=expected['attempts']:raise ValueError('Planned paired attempts changed')
    if file_sha(args.pairs)!=protocol['source_pairs_sha256']:raise ValueError('Native length-source pairs changed')
    pairs={r['pair_id']:r for r in map(json.loads,args.pairs.read_text().splitlines())}
    rows=[json.loads(line) for line in args.index.read_text().splitlines()]
    planned={r['design_id']:r for r in plan['attempts']}
    if len(rows)!=len(planned) or {r['design_id'] for r in rows}!=set(planned):raise ValueError('All-attempt denominator changed')
    cases={r['case_id']:r for r in protocol['cases']};fixtures={};fixture_provenance={}
    for key,case in cases.items():
        source=pairs[case['source_pair_id']]
        if source['evaluation_group']!=case['evaluation_group']:raise ValueError('Native source group changed')
        for prefix,length_key in [('rt','protein_length'),('rna','rna_length')]:
            if digest(source[prefix+'_sequence'])!=case[prefix+'_sha256'] or len(source[prefix+'_sequence'])!=case[length_key]:
                raise ValueError('Native reference sequence changed')
        fixtures[key],fixture_provenance[key]=fixture_sequences(args.fixtures,case)
    results=[]
    for row in rows:
        for key,value in planned[row['design_id']].items():
            if row.get(key)!=value:raise ValueError(f'Index changed planned metadata: {key}')
        source=pairs[row['source_pair_id']]
        result={key:row[key] for key in ['design_id','case_id','condition','generator','mode','seed','source_pair_id','evaluation_group','valid']}
        result['sequence_origin']={
            'protein':'LigandMPNN downstream redesign' if row['generator']==CASCADE_METHOD else 'native control' if row['generator'] is None else 'diffusion output',
            'rna':'unchanged reuse from parent RFD3 output; no new RNA sampling' if row['generator']==CASCADE_METHOD else 'native control' if row['generator'] is None else 'diffusion output'}
        if row['generator']==CASCADE_METHOD:
            result['parent_attempt_id']=row.get('parent_attempt_id');result['rna_parent_attempt_id']=row.get('rna_parent_attempt_id')
        result['comparisons']={}
        for polymer,prefix in [('protein','rt'),('rna','rna')]:
            sequence=row.get(prefix+'_sequence')
            if sequence is not None and (not isinstance(sequence,str) or digest(sequence)!=row.get(prefix+'_sha256')):
                raise ValueError('Actual generated sequence/hash mismatch')
            native=compare_sequence(sequence,source[prefix+'_sequence'],polymer)
            if row['generator'] in {'rfd4_unchanged','rfd4_retron_validation_selected'}:
                fixture=compare_sequence(sequence,fixtures[row['case_id']][polymer],polymer)
                fixture['role']='fully_hidden_public_physical_parsing_fixture'
            else:
                fixture={'status':'not_applicable','reason':'RFD3 native de novo contigs retain no parser fixture atoms; downstream redesign, if present, conditions on the generated backbone' if row['generator'] in {'rfd3na_unchanged',CASCADE_METHOD} else 'Native genomic control is not a generated design'}
            result['comparisons'][polymer]={'native_length_source':native,'hidden_parsing_fixture':fixture}
        results.append(result)
    by_condition=defaultdict(list)
    for row in results:by_condition[row['condition']].append(row)
    summaries={}
    for condition,records in sorted(by_condition.items()):
        summary={'all_planned_attempts':len(records),'comparisons':{},'paired_comparisons':{}}
        summary['sequence_origin']=records[0]['sequence_origin']
        for polymer in ['protein','rna']:
            summary['comparisons'][polymer]={}
            for reference in ['native_length_source','hidden_parsing_fixture']:
                comparisons=[r['comparisons'][polymer][reference] for r in records]
                assessed=[r for r in comparisons if r['status']=='equal_length_positional_comparison']
                summary['comparisons'][polymer][reference]={'equal_length_comparisons':len(assessed),
                    'exact_sequence_matches':sum(r['exact_sequence_match'] for r in assessed),
                    'mean_positional_identity_fraction':sum(r['positional_identity_fraction'] for r in assessed)/len(assessed) if assessed else None}
        for reference in ['native_length_source','hidden_parsing_fixture']:
            paired=[[row['comparisons'][polymer][reference] for polymer in ['protein','rna']] for row in records]
            assessable=[pair for pair in paired if all(r['status']=='equal_length_positional_comparison' for r in pair)]
            changed=sum(all(not r['exact_sequence_match'] for r in pair) for pair in assessable)
            applicable=any(r['status']!='not_applicable' for pair in paired for r in pair)
            summary['paired_comparisons'][reference]={
                'status':'descriptive_comparison' if applicable else 'not_applicable',
                'all_planned_denominator':len(records),'both_assessable_denominator':len(assessable),
                'both_sequences_changed_count':changed,
                'both_sequences_changed_fraction_of_all_planned':changed/len(records) if applicable else None,
                'both_sequences_changed_fraction_of_both_assessable':changed/len(assessable) if assessable else None,
                'definition':'Both sequences canonical and equal to their reference lengths, with neither sequence an exact reference match'}
        summaries[condition]=summary
    out=fresh(args.output)
    (out/'records.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in results))
    report={'all_planned_attempts':len(results),'conditions':summaries,
        'interpretation':'Descriptive equal-length positional sequence identity and differences only. Native length-source sequences were not generation targets; parsing fixtures were hidden. LigandMPNN cascades redesign protein only and reuse parent RNA unchanged: both-sequences-changed versus a reference does not mean both sequences were newly sampled in that stage. Neither recovery nor difference establishes designability, structural correctness, binding, function or sequence novelty.',
        'length_mismatch_policy':'Retained as unassessable positional comparison; no truncation, padding or replacement',
        'source_files':{str(path):file_sha(path) for path in [args.index,args.index_manifest,args.planned,args.pairs,args.fixtures/'manifest.json']},
        'physical_fixture_provenance':fixture_provenance,'records_sha256':file_sha(out/'records.jsonl'),
        'implementation_sha256':file_sha(Path(__file__))}
    write_json(out/'report.json',report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['index','index-manifest','planned','pairs','fixtures','output']:p.add_argument('--'+name,type=Path,required=True)
    evaluate(p.parse_args())

if __name__=='__main__':main()
