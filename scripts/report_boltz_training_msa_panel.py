#!/usr/bin/env python3
"""Assess the one declared TRAIN-donor MSA condition and retain all49 paired outcomes.

CPU only. No prediction, retries, quality-threshold changes, or model selection.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from retro_gan.models import joint_msa_provenance as provenance
from retro_gan.data import boltz_native_features as native

SOURCE_PANEL_SHA = 'fe7190f739549a27d2e76e87f06e85a6e52fc1bf241c7c5c8e471d6ba180a9ae'
PAIRS_SHA = 'ea2b365c9a79be5c5af4000af65de2f3d2e07ab3b259504b0398a9a14a1937ca'
SPLIT_SHA = '5a4ab2560b7f870644f529204c304bd3edfa55cb9e70d391e110989f41b17062'
POLICY_SHA = '9363ff8b2b2457b9f82d33c301d530f418c686ce30ac88843200f804f727e324'
NO_MSA_WORKER_SHA = '308ffaf435d738899b4e46be86986b42567b4b6f7fd76875b165323950c159ff'
ASSESSOR_SHA = '27327b632db33de1d3ad3b0ac08860b856dc894829828e098beec5e7737e21cc'
METRICS = ('protein_mean_plddt', 'rna_mean_plddt', 'minimum_directed_pair_iptm',
           'protein_to_rna_iptm', 'rna_to_protein_iptm', 'residue_contacts_4p5A',
           'heavy_atom_clashes_1p5A', 'protein_bond_outliers', 'rna_bond_outliers')


def read(path): return json.loads(Path(path).read_text())
def sha(path): return provenance.sha(path)
def ref(path): return {'path': str(path), 'sha256': sha(path)}
def optional_ref(path): return ref(path) if path.is_file() else None


def write_new(path, value):
    if path.exists(): raise ValueError('Refusing to overwrite assessment artifact: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def metric_values(assessment):
    values = dict.fromkeys(METRICS)
    if assessment.get('status') != 'assessed': return values
    q = assessment['quality_gate']; g = q['geometry']
    scores = q['directed_pair_iptm']
    values.update(protein_mean_plddt=q['residue_mean_plddt']['A'], rna_mean_plddt=q['residue_mean_plddt']['B'],
                  minimum_directed_pair_iptm=min(scores), protein_to_rna_iptm=scores[0], rna_to_protein_iptm=scores[1],
                  residue_contacts_4p5A=g['RNA_RT_distinct_residue_contacts_4p5A'],
                  heavy_atom_clashes_1p5A=g['interchain_heavy_atom_pairs_below_1p5A'],
                  protein_bond_outliers=g['chains']['A']['backbone_bond_outliers'],
                  rna_bond_outliers=g['chains']['B']['backbone_bond_outliers'])
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values.values()):
        raise ValueError('Nonfinite assessment metric')
    return values


def prediction_paths(folder, inp):
    stem = inp.stem
    pred = folder / ('boltz_results_' + stem) / 'predictions' / stem
    return pred / (stem + '_model_0.cif'), pred / ('confidence_' + stem + '_model_0.json')


def verify_execution(folder, inp, *, kind, case_id):
    """Quality-independent execution audit: poor predictions remain valid observations."""
    execution_path = folder / 'execution.json'; e = read(execution_path)
    expected_worker = {'no_msa': NO_MSA_WORKER_SHA, 'msa': provenance.GENERIC_WORKER_SHA,
                       'calibration': provenance.CALIBRATION_WORKER_SHA}[kind]
    if (e.get('status') != 'completed' or e.get('input_sha256') != sha(inp)
            or e.get('settings_sha256') != provenance.SETTINGS_SHA
            or e.get('cache', {}).get('checkpoint_sha256') != provenance.CHECKPOINT_SHA
            or e.get('source_sha256') != {'boltz.main': provenance.BOLTZ_MAIN_SHA, 'offline_runner': expected_worker}
            or e.get('seed') != 17 or e.get('sample_rank') != 0 or e.get('core_model_modified') is not False):
        raise ValueError('Execution identity/budget differs from reviewed condition')
    if kind == 'msa' and e.get('condition') != provenance.CONDITION_ID:
        raise ValueError('Wrong global MSA condition')
    if kind == 'calibration' and (case_id != provenance.CALIBRATION_CASE_ID
            or e.get('slurm_job_id') != provenance.CALIBRATION_JOB_ID
            or e.get('condition') != 'TRAIN-only-protein-MSA-calibration; separate from frozen no-MSA v1'):
        raise ValueError('Calibration is not the original case/draw')
    prepared = folder / 'prepared.json'
    p = read(prepared)
    if (e.get('prepared_receipt_sha256') != sha(prepared) or p.get('input_sha256') != sha(inp)
            or p.get('settings_sha256') != provenance.SETTINGS_SHA or p.get('source_sha256') != e['source_sha256']
            or p.get('cache', {}).get('checkpoint_sha256') != provenance.CHECKPOINT_SHA):
        raise ValueError('Execution differs from native preparation')
    structure, confidence = prediction_paths(folder, inp)
    plddt = structure.parent / ('plddt_' + inp.stem + '_model_0.npz')
    for artifact in (structure, confidence, plddt):
        key = str(artifact.relative_to(folder)); item = e.get('artifacts', {}).get(key, {})
        if artifact.is_symlink() or not artifact.is_file() or sha(artifact) != item.get('sha256') or artifact.stat().st_size != item.get('bytes'):
            raise ValueError('Structure/confidence differs from execution inventory')
    return e, structure, confidence


def verify_assessment(assessment, structure, confidence, inp, policy):
    if assessment.get('input_structure_sha256') != sha(structure):
        raise ValueError('Assessment structure identity mismatch')
    if assessment.get('status') not in {'assessed', 'invalid_or_unassessable'}:
        raise ValueError('Assessment did not terminate')
    if assessment['status'] == 'assessed':
        expected = {'confidence_sha256': sha(confidence), 'expected_input_sha256': sha(inp), 'policy_sha256': sha(policy)}
        if any(assessment.get(k) != v for k, v in expected.items()):
            raise ValueError('Assessment confidence/input/policy identity mismatch')
    return assessment


def assess_existing_or_new(report_path, structure, confidence, inp, policy, *, create):
    if not report_path.exists():
        if not create: return None
        from retro_gan.evaluation import joint_structure
        if sha(joint_structure.__file__) != ASSESSOR_SHA:
            raise ValueError('Fixed structure assessor changed')
        command = [sys.executable, '-m', 'retro_gan.evaluation.joint_structure', '--structure', str(structure),
                   '--boltz-confidence', str(confidence), '--expected-input', str(inp), '--policy', str(policy),
                   '--output', str(report_path)]
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with (report_path.parent / 'quality_assessment.log').open('x') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        invocation = {'command': command, 'returncode': result.returncode,
                      'assessor_sha256': sha(joint_structure.__file__), 'input_structure_sha256': sha(structure),
                      'confidence_sha256': sha(confidence), 'expected_input_sha256': sha(inp), 'policy_sha256': sha(policy),
                      'assessment': optional_ref(report_path)}
        write_new(report_path.parent / 'assessment_execution.json', invocation)
        if result.returncode or not report_path.exists(): raise ValueError('Unchanged assessor did not produce a completed receipt')
    return verify_assessment(read(report_path), structure, confidence, inp, policy)


def observed_status(folder):
    path = folder / 'execution.json'
    if not path.exists(): return 'worker_failed' if (folder / 'failed_process.json').exists() else 'missing_prediction'
    try:
        execution = read(path)
        if not isinstance(execution, dict): return 'malformed_execution_receipt'
        return {'completed': 'completed', 'failed': 'worker_failed', 'running': 'incomplete_prediction'}.get(execution.get('status'), 'unknown_execution_status')
    except (OSError, ValueError):
        return 'malformed_execution_receipt'


def summarize_pairs(rows):
    result = {}
    for split in ('train', 'validation'):
        subset = [r for r in rows if r['split'] == split]
        summary = {'planned': len(subset), 'conditions': {}, 'paired_msa_minus_no_msa': {}}
        for condition in ('no_msa', 'msa'):
            summary['conditions'][condition] = {
                'prediction_status_counts': dict(Counter(r[condition]['prediction_status'] for r in subset)),
                'assessment_status_counts': dict(Counter(r[condition]['assessment_status'] for r in subset)),
                'qualified': sum(r[condition]['joint_quality_pass'] for r in subset)}
        for metric in METRICS:
            pairs = [(r['no_msa']['metrics'][metric], r['msa']['metrics'][metric]) for r in subset
                     if r['no_msa']['metrics'][metric] is not None and r['msa']['metrics'][metric] is not None]
            summary['paired_msa_minus_no_msa'][metric] = {'paired_count': len(pairs),
                'mean_difference': sum(b-a for a,b in pairs)/len(pairs) if pairs else None,
                'no_msa_mean': sum(a for a,b in pairs)/len(pairs) if pairs else None,
                'msa_mean': sum(b for a,b in pairs)/len(pairs) if pairs else None}
        result[split] = summary
    return result


def baseline_record(source, root, policy):
    record = {'prediction_status': observed_status(root / 'cases' / source['case_id']),
              'assessment_status': 'missing', 'joint_quality_pass': False, 'metrics': dict.fromkeys(METRICS), 'refs': {}}
    folder = root / 'cases' / source['case_id']; inp = root / 'inputs' / (source['case_id'] + '.yaml')
    record['refs']['execution'] = optional_ref(folder / 'execution.json')
    if record['prediction_status'] != 'completed': return record
    try:
        if sha(inp) != source['input_sha256']: raise ValueError('No-MSA input differs from original cohort')
        _, structure, confidence = verify_execution(folder, inp, kind='no_msa', case_id=source['case_id'])
        report_path = folder / 'quality_assessment.json'
        assessment = assess_existing_or_new(report_path, structure, confidence, inp, policy, create=False)
        record['refs'].update(input=ref(inp), structure=ref(structure), confidence=ref(confidence), assessment=optional_ref(report_path))
        if assessment is None: return record
        record.update(assessment_status=assessment['status'], metrics=metric_values(assessment),
                      joint_quality_pass=assessment.get('quality_gate', {}).get('joint_quality_pass') is True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        record.update(prediction_status='identity_or_artifact_failed', assessment_status='untrusted', error=str(error))
    return record


def build(args):
    # All paths are explicit existing artifacts; none are rewritten to force agreement.
    paths = {'prospective_plan': args.plan, 'source_panel': args.source_panel, 'source_pairs': args.pairs,
             'source_split': args.split_manifest, 'donor_prepared': args.donor_root/'prepared.json',
             'donor_index': args.donor_root/'donor_index.json', 'donor_database': args.donor_root/'donors.fasta',
             'alignment_manifest': args.alignment_manifest, 'settings': args.settings, 'quality_policy': args.policy}
    fixed = {'prospective_plan': provenance.PLAN_SHA, 'source_panel': SOURCE_PANEL_SHA, 'source_pairs': PAIRS_SHA,
             'source_split': SPLIT_SHA, 'alignment_manifest': provenance.ALIGNMENT_SHA,
             'settings': provenance.SETTINGS_SHA, 'quality_policy': POLICY_SHA}
    for key, digest in fixed.items():
        if sha(paths[key]) != digest: raise ValueError('Frozen input changed: ' + key)
    if sha(native.__file__) != provenance.GATE_IMPLEMENTATION_SHA: raise ValueError('Native-feature implementation changed')
    for name in ('derived_condition_manifest.json', 'qualified_all_manifest.json', 'paired_noMSA_vs_MSA.json'):
        if (args.root/name).exists(): raise ValueError('Report destination already finalized: ' + name)
    source = read(args.source_panel); aligned = read(args.alignment_manifest)
    original_index = {r['case_id']: r for r in source['cases']}
    alignment_index = provenance.verify_cohort(aligned['cases'], original_index, 'alignment')
    preparation_path = args.root/'native_preparation_manifest.json'
    preparation = read(preparation_path)
    preparation_index = provenance.verify_cohort(preparation['cases'], original_index, 'native preparation')
    identity = preparation['identity']
    if (identity.get('alignment_manifest_sha256') != provenance.ALIGNMENT_SHA
            or identity.get('source_panel_sha256') != SOURCE_PANEL_SHA
            or identity.get('worker_sha256') != provenance.GENERIC_WORKER_SHA
            or identity.get('native_gate_implementation_sha256') != provenance.GATE_IMPLEMENTATION_SHA
            or identity.get('settings_sha256') != provenance.SETTINGS_SHA):
        raise ValueError('Native preparation root identity changed')
    paths['native_preparation'] = preparation_path
    pairs = [json.loads(x) for x in args.pairs.read_text().splitlines() if x]
    pair_index = {r['pair_id']: r for r in pairs}
    records=[]; paired=[]; qualified=[]; errors=[]
    for original in source['cases']:
        cid = original['case_id']; row = alignment_index[cid]; pair = pair_index[original['pair_id']]
        original_input = args.source_panel.parent/original['input_path']
        derived_input = args.alignment_manifest.parent/row['input_path']
        a3m = Path(read(derived_input)['sequences'][0]['protein']['msa'])
        is_pilot = cid == provenance.CALIBRATION_CASE_ID
        folder = args.calibration_root if is_pilot else args.root/'cases'/cid
        inp = args.calibration_input if is_pilot else derived_input
        gate = args.root/'calibration_reuse/source_native_feature_attestation.json' if is_pilot else folder/'native_msa_gate.json'
        report_path = folder/'quality_assessment.json'
        item = {k: original[k] for k in ('case_id','pair_id','evaluation_group','split')}
        item.update(prediction_status=observed_status(folder), refs={
            'original_input': ref(original_input), 'derived_input': ref(derived_input), 'execution_input': ref(inp),
            'a3m': ref(a3m), 'prepared': optional_ref(folder/'prepared.json'), 'native_feature_gate': optional_ref(gate),
            'execution': optional_ref(folder/'execution.json'), 'structure': None, 'confidence': None, 'assessment': None,
            'reuse_equivalence': None, 'failed_process': optional_ref(folder/'failed_process.json')})
        outcome = {'prediction_status': item['prediction_status'], 'assessment_status':'missing',
                   'joint_quality_pass':False, 'metrics':dict.fromkeys(METRICS)}
        try:
            provenance.verify_input_change(original_input, derived_input, a3m, pair)
            if sha(a3m) != row['A3M_sha256'] or sha(derived_input) != row['input_sha256']:
                raise ValueError('Derived input/A3M differs from frozen alignment inventory')
            if item['prediction_status']=='completed':
                prepared_case = preparation_index[cid]
                if prepared_case.get('status') != 'native_features_verified':
                    raise ValueError('Completed prediction lacks its verified native preparation')
                for name, file_name in [('prepared','prepared.json'),('native_feature_gate','native_msa_gate.json')]:
                    if sha(provenance.reference(prepared_case.get(name), cid+'.'+name)) != sha(args.root/'cases'/cid/file_name):
                        raise ValueError('Case native preparation differs from full49 inventory')
                actual_a3m=Path(read(inp)['sequences'][0]['protein']['msa'])
                if sha(actual_a3m)!=sha(a3m):raise ValueError('Actually consumed A3M differs')
                provenance.verify_input_change(original_input,inp,actual_a3m,pair)
                provenance.verify_native_gate(gate,folder/'prepared.json',inp,original_input,a3m,cid,pair)
                e,structure,confidence=verify_execution(folder,inp,kind='calibration' if is_pilot else 'msa',case_id=cid)
                item['refs'].update(structure=ref(structure),confidence=ref(confidence))
                if is_pilot:
                    reuse_path=args.root/'calibration_reuse/reuse_equivalence.json'
                    if not reuse_path.exists():
                        equivalence=native.reuse(cid,inp,folder,gate,folder/'native_msa_gate.json',folder/'execution.json',
                            derived_input,args.root/'cases'/cid,args.root/'cases'/cid/'native_msa_gate.json')
                        write_new(reuse_path,equivalence)
                    item['refs']['reuse_equivalence']=ref(reuse_path)
                    refs={k:Path(v['path']) for k,v in item['refs'].items() if v is not None}
                    provenance.verify_reuse(item['refs']['reuse_equivalence'],refs,cid,pair,original_input,a3m)
                elif e.get('native_msa_gate_sha256')!=sha(gate):raise ValueError('Execution does not bind actual native feature gate')
                assessment=assess_existing_or_new(report_path,structure,confidence,inp,args.policy,create=True)
                item['refs']['assessment']=ref(report_path)
                outcome.update(assessment_status=assessment['status'],metrics=metric_values(assessment),
                    joint_quality_pass=assessment.get('quality_gate',{}).get('joint_quality_pass') is True,
                    quality_failure_reasons=assessment.get('quality_gate',{}).get('failure_reasons',[]))
                if outcome['joint_quality_pass']:
                    qualified.append({**{k:original.get(k) for k in ('case_id','pair_id','evaluation_group','split','rna_family','protein_scope','rna_scope')},
                        'input_sha256':sha(inp),'structure_path':str(structure),'structure_sha256':sha(structure),
                        'filter_receipt_path':str(report_path),'filter_receipt_sha256':sha(report_path),'filter_pass':True,
                        'source_kind':'Boltz2_predicted_pseudo_structure_not_experimental'})
            elif item['prediction_status'] in {'incomplete_prediction','unknown_execution_status','malformed_execution_receipt'}:
                raise ValueError('Durable execution is unfinished; no live scheduler claim')
        except (OSError,ValueError,KeyError,TypeError) as error:
            item['verification_error']=str(error);outcome.update(assessment_status='verification_failed',error=str(error))
            errors.append({'case_id':cid,'error':str(error)})
        item['assessment_status']=outcome['assessment_status'];records.append(item)
        paired.append({**{k:original[k] for k in ('case_id','pair_id','evaluation_group','split')},
                       'input_sequence_hashes':{'rt':pair['rt_sha256'],'rna':pair['rna_sha256']},
                       'no_msa':baseline_record(original,args.no_msa_root,args.policy),'msa':outcome})
    condition={'schema_version':'retro_gan.derived_teacher.v1','condition_id':provenance.CONDITION_ID,
        'status':'assessment_complete' if not errors else 'verification_incomplete','ready_for_qualification':not errors,
        'refs':{k:ref(p) for k,p in paths.items()},'gate_implementation':ref(Path(native.__file__)),
        'report_implementation':ref(Path(__file__)),'cases':records,'errors':errors,'all49_retained':True}
    condition_path=args.root/'derived_condition_manifest.json'
    if not errors:
        try:
            # Validate the complete candidate bytes before finalizing any ready manifest.
            with tempfile.TemporaryDirectory(dir=args.root,prefix='assessment-validation-') as temporary:
                candidate=Path(temporary)/'candidate.json';write_new(candidate,condition)
                context=provenance.load_condition(candidate,args.source_panel,args.pairs,args.split_manifest,pairs)
                provenance.verify_qualified_inventory(context,qualified)
                for case in qualified:provenance.verify_qualified_case(context,case,read(case['filter_receipt_path']))
        except (OSError,ValueError,KeyError,TypeError) as error:
            errors.append({'scope':'final training provenance','error':str(error)})
            condition.update(status='verification_incomplete',ready_for_qualification=False)
    write_new(condition_path,condition)
    if not errors:
        write_new(args.root/'qualified_all_manifest.json',{'identity':{
            'input_manifest_sha256':SOURCE_PANEL_SHA,'condition_id':provenance.CONDITION_ID,
            'derived_condition_manifest_sha256':sha(condition_path),'quality_policy_sha256':POLICY_SHA},
            'cases':qualified,'counts':{s:sum(r['split']==s for r in qualified) for s in ('train','validation')},
            'experimental_transfer_cases_included':False,'evidence':'confidence_filtered_predicted_pseudo_labels'})
    report={'condition_manifest':ref(condition_path),'implementation':ref(Path(__file__)),
        'planned_cases':49,'all49_retained':True,'cases':paired,'by_split':summarize_pairs(paired),
        'qualification_ready':not errors,'verification_errors':errors,
        'scope':'Paired descriptive confidence/geometry, not accuracy, binding or activity. Shared TRAIN-donor database; family-related observations are not independent replicates. No confidence intervals or per-case condition selection.',
        'baseline_policy':'Original no-MSA outputs/assessments read-only; global MSA condition prospectively declared.',
        'no_training_or_prediction_performed':True}
    write_new(args.root/'paired_noMSA_vs_MSA.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    defaults={'root':'outputs/joint-boltz-full49-training-msa-v1','no-msa-root':'outputs/joint-boltz-panel-cli-v2',
        'calibration-root':'outputs/joint-boltz-training-msa-v1',
        'calibration-input':'data/structure_reference/boltz_train_msa_calibration_v1/native_input.yaml',
        'source-panel':'data/structure_reference/boltz_panel_v1/manifest.json',
        'alignment-manifest':'data/structure_reference/boltz_full49_train_msa_v1/manifest.json',
        'pairs':'data/benchmark/full5518_model_v1/model_pairs.jsonl','split-manifest':'data/benchmark/full5518_model_v1/split_manifest.json',
        'donor-root':'data/structure_reference/boltz_train_msa_calibration_v1',
        'plan':'configs/joint_codesign/boltz_full49_training_msa_condition_v1.json',
        'settings':'configs/joint_codesign/boltz_prediction_v1.json','policy':'configs/joint_codesign/boltz_quality_filter_v1.json'}
    for name,default in defaults.items():p.add_argument('--'+name,type=Path,default=Path(default))
    a=p.parse_args();report=build(a)
    print(json.dumps({'planned':49,'qualification_ready':report['qualification_ready'],'by_split':report['by_split']}))
    if not report['qualification_ready']:raise SystemExit(1)


if __name__=='__main__':main()
