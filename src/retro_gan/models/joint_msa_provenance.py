"""Fail-closed provenance checks for the declared TRAIN-donor MSA teacher condition.

This module validates artifacts; it never modifies inputs, selects predictions,
or relaxes the frozen structure-quality or partition rules.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

CONDITION_ID = 'boltz2_train_donor_protein_msa_v1'
PLAN_SHA = 'acff7537c22e0440cc00ff20a7afdcc4b024b125b9c1b79b5cb770eb277c9b63'
SETTINGS_SHA = '8c592f2023e6e57bf0e21520e86500f50270a90ab91efa5d73439bd2b128e8f9'
CHECKPOINT_SHA = '090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1'
BOLTZ_MAIN_SHA = 'b5ded4dac1552af2e079c335d56e64ea580b4d5ca0202a9542385ce3e318c3b3'
GENERIC_WORKER_SHA = '52cb0f3159d1f16b22651b8f3cb1db2c7da62cb38798935dfae39db5dbea6cab'
CALIBRATION_WORKER_SHA = 'babdcda3456766bfd0d898843970a78708474053eecdb4c93b8de28afd1ca567'
CALIBRATION_CASE_ID = 'train_a9d3ec82f5a81610'
CALIBRATION_JOB_ID = '56955285'
ALIGNMENT_SHA = 'ad6dffb4873e97035bba245503f83ed911f717aa8cc156d953a8c59b3bb2c75a'
# Independently reviewed before full-panel prediction outcomes.
GATE_IMPLEMENTATION_SHA = '7dba095813c806dcc4694cceb41acd7ff92cc49fcd332dbd2068e9fc9ee181a6'
NATIVE_PARSER_SHA = {
    'boltz.main': BOLTZ_MAIN_SHA,
    'boltz.data.parse.a3m': '2399c3d7a918556d4d3ca78b10c9bb2381a7110aed664f5b16dc70f3dc262a2d',
    'boltz.data.parse.schema': 'c0dae4c89c4c4a22175a433b5a0c68860329d2a292c76224328bdde19b73b743',
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def reference(value, label):
    """References are explicit project paths and hashes, never optional for a used label."""
    if not isinstance(value, dict) or set(value) != {'path', 'sha256'}:
        raise ValueError('Missing or malformed artifact reference: ' + label)
    path = Path(value['path'])
    if path.is_symlink() or not path.is_file() or sha(path) != value['sha256']:
        raise ValueError('Artifact checksum/path mismatch: ' + label)
    return path


def verify_training_donors(donors, pairs):
    """Reconstruct the exact allowed donor set and every source pair from frozen TRAIN."""
    expected = {}
    for pair in pairs:
        if pair['split'] != 'train':
            continue
        sequence = pair['rt_sequence']
        digest = hashlib.sha256(sequence.encode()).hexdigest()
        if digest != pair['rt_sha256']:
            raise ValueError('Frozen training RT hash mismatch')
        item = expected.setdefault(digest, {'sequence': sequence, 'source_train_pairs': []})
        item['source_train_pairs'].append({key: pair[key] for key in ('pair_id', 'evaluation_group', 'split')})
    if set(donors) != set(expected):
        raise ValueError('Donor database differs from frozen TRAIN RT set')
    for digest, wanted in expected.items():
        actual = donors[digest]
        if set(actual) != set(wanted) or actual['sequence'] != wanted['sequence']:
            raise ValueError('Donor sequence or provenance schema mismatch')
        if sorted(actual['source_train_pairs'], key=lambda r: r['pair_id']) != sorted(wanted['source_train_pairs'], key=lambda r: r['pair_id']):
            raise ValueError('Donor provenance includes nontraining, missing or duplicate pairs')


def verify_input_change(original_path, derived_path, a3m_path, native_pair):
    original, derived = read(original_path), read(derived_path)
    if (original.get('sequences') != [
            {'protein': {'id': 'A', 'sequence': native_pair['rt_sequence'], 'msa': 'empty'}},
            {'rna': {'id': 'B', 'sequence': native_pair['rna_sequence']}}]
            or original.get('version') != 1):
        raise ValueError('Original input differs from frozen RT/RNA sequences')
    altered = copy.deepcopy(original)
    sequences = derived.get('sequences')
    if not isinstance(sequences, list) or len(sequences) != 2 or not isinstance(sequences[0], dict):
        raise ValueError('Derived input must retain both original polymer entries')
    msa = sequences[0].get('protein', {}).get('msa')
    if not isinstance(msa, str) or Path(msa).resolve() != Path(a3m_path).resolve():
        raise ValueError('Derived input does not reference the audited A3M')
    altered['sequences'][0]['protein']['msa'] = msa
    if derived != altered:
        raise ValueError('Derived input changed more than the protein MSA field')
    return sha(derived_path)


def verify_prediction_artifacts(execution_path, structure_path, confidence_path,
                                assessment, input_sha256, policy_sha256, *,
                                case_id=None, calibration_reuse=False):
    """Bind the actual filtered confidence and coordinates to one completed native draw."""
    execution = read(execution_path)
    worker = GENERIC_WORKER_SHA
    condition = CONDITION_ID
    if calibration_reuse:
        if case_id != CALIBRATION_CASE_ID or execution.get('slurm_job_id') != CALIBRATION_JOB_ID:
            raise ValueError('Calibration reuse is restricted to the original case and prediction job')
        worker = CALIBRATION_WORKER_SHA
        condition = 'TRAIN-only-protein-MSA-calibration; separate from frozen no-MSA v1'
    if (execution.get('source_sha256', {}).get('offline_runner') != worker
            or execution.get('condition') != condition):
        raise ValueError('Prediction worker or declared input condition differs from reviewed execution')
    if (execution.get('status') != 'completed'
            or execution.get('input_sha256') != input_sha256
            or execution.get('settings_sha256') != SETTINGS_SHA
            or execution.get('cache', {}).get('checkpoint_sha256') != CHECKPOINT_SHA
            or execution.get('source_sha256', {}).get('boltz.main') != BOLTZ_MAIN_SHA
            or execution.get('seed') != 17 or execution.get('sample_rank') != 0
            or execution.get('core_model_modified') is not False):
        raise ValueError('Prediction identity, budget or completed status mismatch')
    artifact_root = Path(execution_path).parent.resolve()
    for path in (Path(structure_path), Path(confidence_path)):
        try:
            relative = str(path.resolve().relative_to(artifact_root))
        except ValueError as exc:
            raise ValueError('Prediction artifact is outside its recorded execution') from exc
        record = execution.get('artifacts', {}).get(relative, {})
        if record.get('sha256') != sha(path) or record.get('bytes') != path.stat().st_size:
            raise ValueError('Prediction artifact differs from execution inventory')
    expected = {'input_structure_sha256': sha(structure_path),
                'confidence_sha256': sha(confidence_path),
                'expected_input_sha256': input_sha256, 'policy_sha256': policy_sha256}
    if any(assessment.get(k) != v for k, v in expected.items()):
        raise ValueError('Filter receipt does not bind actual structure/confidence/input/policy')
    if assessment.get('status') != 'assessed' or assessment.get('quality_gate', {}).get('joint_quality_pass') is not True:
        raise ValueError('Derived structure did not pass unchanged quality policy')
    return execution


def verify_cohort(rows, expected, label):
    index = {row['case_id']: row for row in rows}
    if len(rows) != 49 or len(index) != 49 or set(index) != set(expected):
        raise ValueError('All49 original cases required in ' + label)
    for case_id, row in index.items():
        if any(row.get(k) != expected[case_id][k]
               for k in ('pair_id', 'evaluation_group', 'split')):
            raise ValueError('Original case/group/split binding mismatch: ' + label)
    return index


def verify_qualified_inventory(context, qualified_cases):
    """Use every passing draw from the one declared condition, without cherry-picking."""
    passing = set()
    for case_id, row in context['cases'].items():
        if row.get('prediction_status') != 'completed':
            continue
        assessment = read(reference(row.get('refs', {}).get('assessment'), case_id + '.assessment'))
        if assessment.get('status') not in {'assessed', 'invalid_or_unassessable'}:
            raise ValueError('Completed prediction lacks a final quality assessment')
        if (assessment.get('status') == 'assessed'
                and assessment.get('quality_gate', {}).get('joint_quality_pass') is True):
            passing.add(case_id)
    supplied = [case['case_id'] for case in qualified_cases]
    if len(supplied) != len(set(supplied)) or set(supplied) != passing:
        raise ValueError('Qualified subset must include exactly all passing global-condition cases')


def load_condition(path, source_panel, pairs_path, split_path, pairs):
    """Verify the entire prospective cohort, not merely its successful subset."""
    manifest = read(path)
    if (manifest.get('schema_version') != 'retro_gan.derived_teacher.v1'
            or manifest.get('condition_id') != CONDITION_ID):
        raise ValueError('Undeclared derived teacher condition')
    if manifest.get('status') != 'assessment_complete' or manifest.get('ready_for_qualification') is not True:
        raise ValueError('Derived teacher assessment/provenance is incomplete')
    if GATE_IMPLEMENTATION_SHA is None or NATIVE_PARSER_SHA is None:
        raise ValueError('Native-feature implementation has not been pinned after review')
    if sha(reference(manifest.get('gate_implementation'), 'gate_implementation')) != GATE_IMPLEMENTATION_SHA:
        raise ValueError('Native-feature gate implementation differs from reviewed source')
    names = ('prospective_plan', 'source_panel', 'source_pairs', 'source_split',
             'donor_prepared', 'donor_index', 'donor_database', 'alignment_manifest',
             'settings', 'quality_policy')
    refs = {key: reference(manifest['refs'].get(key), key) for key in names}
    if sha(refs['prospective_plan']) != PLAN_SHA or sha(refs['alignment_manifest']) != ALIGNMENT_SHA:
        raise ValueError('Prospective global MSA plan or reviewed alignment inventory changed')
    plan = read(refs['prospective_plan'])
    for name, supplied in [('source_panel', source_panel), ('source_pairs', pairs_path),
                           ('source_split', split_path)]:
        if sha(refs[name]) != sha(supplied):
            raise ValueError('Derived source differs from supplied frozen data: ' + name)
    panel = read(source_panel)
    splits = read(split_path)
    if (sha(source_panel) != plan['cohort_manifest_sha256']
            or splits['pairs_sha256'] != sha(pairs_path)
            or panel['source_pairs_sha256'] != sha(pairs_path)
            or panel['source_split_sha256'] != sha(split_path)
            or sha(refs['settings']) != SETTINGS_SHA
            or plan['settings_sha256'] != SETTINGS_SHA
            or sha(refs['quality_policy']) != plan['quality_policy_sha256']):
        raise ValueError('Source cohort/settings/policy binding mismatch')
    for pair in pairs:
        assignment = splits['assignments'][pair['pair_id']]
        if any(pair.get(k) != value for k, value in assignment.items()):
            raise ValueError('Frozen pair differs from its partition assignment')
    donor_prepared = read(refs['donor_prepared'])
    if (sha(refs['donor_prepared']) != plan['donor_prepared_sha256']
            or donor_prepared['pairs_sha256'] != sha(pairs_path)
            or donor_prepared['split_manifest_sha256'] != sha(split_path)
            or donor_prepared['policy'] != plan['alignment_policy']
            or sha(refs['donor_database']) != plan['donor_database_sha256']
            or donor_prepared['files'].get('donor_index.json') != sha(refs['donor_index'])
            or donor_prepared['files'].get('donors.fasta') != sha(refs['donor_database'])):
        raise ValueError('Frozen donor preparation/database binding mismatch')
    donors = read(refs['donor_index'])
    verify_training_donors(donors, pairs)
    if len(donors) != 988 or sum(len(r['source_train_pairs']) for r in donors.values()) != 990:
        raise ValueError('Unexpected frozen training donor counts')
    alignment = read(refs['alignment_manifest'])
    if (alignment['plan_sha256'] != PLAN_SHA
            or alignment['source_cohort_sha256'] != sha(source_panel)
            or alignment['donor_prepared_sha256'] != sha(refs['donor_prepared'])
            or alignment['donor_database_sha256'] != sha(refs['donor_database'])
            or alignment['policy'] != plan['alignment_policy']
            or alignment.get('all49_retained') is not True):
        raise ValueError('Full-cohort alignment provenance mismatch')
    expected = {row['case_id']: row for row in panel['cases']}
    index = verify_cohort(manifest['cases'], expected, 'derived condition')
    align_index = verify_cohort(alignment['cases'], expected, 'alignment inventory')
    if sum(r['split'] == 'train' for r in index.values()) != 33 or sum(r['split'] == 'validation' for r in index.values()) != 16:
        raise ValueError('Original33train/16validation partition changed')
    return {'manifest': manifest, 'manifest_sha256': sha(path), 'refs': refs,
            'cases': index, 'alignment_cases': align_index, 'original_cases': expected,
            'pairs': {r['pair_id']: r for r in pairs}, 'donors': donors}


def verify_native_gate(gate_path, prepared_path, input_path, original_path, a3m_path,
                       case_id, pair):
    gate, prepared = read(gate_path), read(prepared_path)
    if GATE_IMPLEMENTATION_SHA is None or NATIVE_PARSER_SHA is None:
        raise ValueError('Native-feature implementation has not been pinned after review')
    if (gate.get('schema_version') != 'retro_gan.boltz_native_features.v1'
            or gate.get('status') != 'native_protein_MSA_parser_verified'
            or gate.get('audit_implementation_sha256') != GATE_IMPLEMENTATION_SHA
            or gate.get('source_sha256') != NATIVE_PARSER_SHA
            or gate.get('case_id') != case_id):
        raise ValueError('Native-feature gate implementation/parser/case identity mismatch')
    expected = {'prepared_receipt_sha256': sha(prepared_path), 'input_sha256': sha(input_path),
                'original_input_sha256': sha(original_path), 'A3M_sha256': sha(a3m_path)}
    if any(gate.get(k) != v for k, v in expected.items()):
        raise ValueError('Native-feature gate artifact binding mismatch')
    molecular = {'protein_sha256': pair['rt_sha256'], 'rna_sha256': pair['rna_sha256'],
                 'protein_length': len(pair['rt_sequence']), 'rna_length': len(pair['rna_sequence'])}
    if gate.get('molecular_identity') != molecular:
        raise ValueError('Native gate molecular identities changed')
    if (gate.get('query_columns') != len(pair['rt_sequence'])
            or gate.get('raw_A3M_rows', 0) < 1 or gate.get('native_deduplicated_rows', 0) < 1
            or gate['native_deduplicated_rows'] > gate['raw_A3M_rows']
            or not isinstance(gate.get('protein_chain_native_MSA_id'), str)
            or gate.get('RNA_chain_native_MSA_id') != -1):
        raise ValueError('Native MSA dimensions/chain assignment mismatch')
    for key in ('all_native_residue_tokens_match_A3M', 'all_insertion_deletion_features_match_A3M',
                'processed_MSA_matches_direct_native_parser'):
        if gate.get(key) is not True:
            raise ValueError('Native MSA feature verification failed: ' + key)
    if (prepared.get('input_sha256') != sha(input_path)
            or prepared.get('settings_sha256') != SETTINGS_SHA
            or prepared.get('cache', {}).get('checkpoint_sha256') != CHECKPOINT_SHA
            or prepared.get('source_sha256', {}).get('boltz.main') != BOLTZ_MAIN_SHA
            or gate.get('processed_files') != prepared.get('processed_files')):
        raise ValueError('Native gate/prepared execution provenance mismatch')
    processed_msa = Path(gate['processed_MSA_path'])
    if sha(processed_msa) != gate['processed_MSA_sha256']:
        raise ValueError('Processed MSA changed after native gate')
    processed_root = processed_msa.parent.parent
    files = prepared['processed_files']
    if files.get('manifest.json', {}).get('sha256') != prepared.get('processed_manifest_sha256'):
        raise ValueError('Prepared manifest inventory mismatch')
    for name, item in files.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe processed artifact path')
        artifact = processed_root / relative
        if artifact.is_symlink() or not artifact.is_file() or sha(artifact) != item['sha256'] or artifact.stat().st_size != item['bytes']:
            raise ValueError('Processed artifact changed after native verification')
    arrays = gate.get('processed_array_content_sha256')
    expected_arrays = {name.replace(Path(input_path).stem, '{record}')
                       for name in files if Path(name).suffix == '.npz'}
    if (not isinstance(arrays, dict) or not arrays or set(arrays) != expected_arrays
            or any(not isinstance(fields, dict) or not fields
                   or any(not isinstance(digest, str) or len(digest) != 64 for digest in fields.values())
                   for fields in arrays.values())):
        raise ValueError('Missing bound native array-content inventory')
    if gate.get('native_polymer_residue_tokens_match_input') is not True:
        raise ValueError('Native polymer sequence tokens were not verified')
    return gate, prepared


def verify_reuse(ref, refs, case_id, pair, original_path, a3m_path):
    path = reference(ref, 'reuse_equivalence')
    receipt = read(path)
    if (receipt.get('schema_version') != 'retro_gan.boltz_feature_reuse.v1'
            or receipt.get('status') != 'native_features_equivalent_original_draw_preserved'
            or receipt.get('audit_implementation_sha256') != GATE_IMPLEMENTATION_SHA
            or receipt.get('case_id') != case_id
            or receipt.get('allowed_differences') != ['input path', 'record identifier metadata']
            or receipt.get('A3M_sha256') != sha(a3m_path)
            or receipt.get('no_new_prediction') is not True
            or receipt.get('full_processed_arrays_equal') is not True
            or receipt.get('nonarray_molecular_files_equal') is not True):
        raise ValueError('Calibration reuse is not an audited identical-feature original draw')
    mapping = {'source_input': 'execution_input', 'source_prepared': 'prepared',
               'source_execution': 'execution', 'derived_input': 'derived_input',
               'source_native_feature_attestation': 'native_feature_gate'}
    for name, case_name in mapping.items():
        if sha(reference(receipt.get(name), 'reuse.' + name)) != sha(refs[case_name]):
            raise ValueError('Reuse source/derived reference differs from case: ' + name)
    source_gate = reference(receipt.get('source_gate'), 'reuse.source_gate')
    execution = read(refs['execution'])
    if execution.get('native_msa_gate_sha256') != sha(source_gate):
        raise ValueError('Original prediction does not bind original native gate')
    derived_prepared = reference(receipt.get('derived_prepared'), 'reuse.derived_prepared')
    derived_gate_path = reference(receipt.get('derived_gate'), 'reuse.derived_gate')
    actual_gate, _ = verify_native_gate(refs['native_feature_gate'], refs['prepared'],
                                      refs['execution_input'], original_path, a3m_path, case_id, pair)
    derived_gate, _ = verify_native_gate(derived_gate_path, derived_prepared,
                                       refs['derived_input'], original_path, a3m_path, case_id, pair)
    arrays = actual_gate['processed_array_content_sha256']
    if (receipt.get('molecular_identity') != actual_gate['molecular_identity']
            or receipt.get('source_array_content_sha256') != arrays
            or receipt.get('derived_array_content_sha256') != arrays
            or derived_gate['processed_array_content_sha256'] != arrays
            or not actual_gate.get('normalized_nonarray_features_sha256')
            or derived_gate.get('normalized_nonarray_features_sha256') != actual_gate['normalized_nonarray_features_sha256']):
        raise ValueError('Calibration native arrays differ from panel input')
    return sha(path)


def verify_qualified_case(context, case, filter_receipt):
    case_id = case['case_id']
    row = context['cases'].get(case_id)
    original = context['original_cases'].get(case_id)
    if row is None or original is None or row.get('prediction_status') != 'completed':
        raise ValueError('Qualified case is absent or did not complete in global condition')
    if any(case.get(k) != original[k] for k in ('pair_id', 'evaluation_group', 'split')):
        raise ValueError('Qualified case is not its original frozen case')
    pair = context['pairs'][case['pair_id']]
    names = ('original_input', 'derived_input', 'execution_input', 'a3m', 'prepared',
             'native_feature_gate', 'execution', 'structure', 'confidence', 'assessment')
    refs = {key: reference(row['refs'].get(key), case_id + '.' + key) for key in names}
    if (sha(refs['original_input']) != original['input_sha256']
            or sha(refs['structure']) != case['structure_sha256']
            or sha(refs['assessment']) != case['filter_receipt_sha256']
            or read(refs['assessment']) != filter_receipt):
        raise ValueError('Qualified structure/filter/original input binding mismatch')
    aligned = context['alignment_cases'][case_id]
    if sha(refs['derived_input']) != aligned['input_sha256'] or sha(refs['a3m']) != aligned['A3M_sha256']:
        raise ValueError('Derived input or A3M differs from full49 alignment inventory')
    verify_input_change(refs['original_input'], refs['derived_input'], refs['a3m'], pair)
    # Reused calibration can reference a different path with the same audited bytes.
    actual_msa_path = Path(read(refs['execution_input'])['sequences'][0]['protein']['msa'])
    if sha(actual_msa_path) != sha(refs['a3m']):
        raise ValueError('Actually consumed A3M differs from panel A3M')
    actual_input_sha = verify_input_change(refs['original_input'], refs['execution_input'], actual_msa_path, pair)
    gate, prepared = verify_native_gate(refs['native_feature_gate'], refs['prepared'],
                                       refs['execution_input'], refs['original_input'], refs['a3m'], case_id, pair)
    calibration_reuse = actual_input_sha != sha(refs['derived_input'])
    execution = verify_prediction_artifacts(refs['execution'], refs['structure'], refs['confidence'],
                                            filter_receipt, actual_input_sha, sha(context['refs']['quality_policy']),
                                            case_id=case_id, calibration_reuse=calibration_reuse)
    if execution.get('prepared_receipt_sha256') != sha(refs['prepared']) or execution.get('source_sha256') != prepared.get('source_sha256'):
        raise ValueError('Prediction differs from native preparation identity')
    reuse_sha = None
    if calibration_reuse:
        reuse_sha = verify_reuse(row['refs'].get('reuse_equivalence'), refs, case_id, pair,
                                 refs['original_input'], refs['a3m'])
    elif execution.get('native_msa_gate_sha256') != sha(refs['native_feature_gate']):
        raise ValueError('Prediction does not bind its native feature gate')
    if case.get('input_sha256') != actual_input_sha:
        raise ValueError('Qualified input hash must identify actual consumed input')
    return {'condition_id': CONDITION_ID, 'condition_manifest_sha256': context['manifest_sha256'],
            'actual_input_sha256': actual_input_sha, 'panel_derived_input_sha256': sha(refs['derived_input']),
            'native_feature_gate_sha256': sha(refs['native_feature_gate']),
            'A3M_sha256': sha(refs['a3m']), 'execution_sha256': sha(refs['execution']),
            'confidence_sha256': sha(refs['confidence']), 'reuse_equivalence_sha256': reuse_sha}
