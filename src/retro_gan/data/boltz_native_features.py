"""Audit native Boltz MSA features and certify reuse of one existing prediction."""
import argparse
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import zipfile
from pathlib import Path

SOURCE_PANEL_SHA = 'fe7190f739549a27d2e76e87f06e85a6e52fc1bf241c7c5c8e471d6ba180a9ae'
NATIVE_SOURCE_SHA = {
    'boltz.main': 'b5ded4dac1552af2e079c335d56e64ea580b4d5ca0202a9542385ce3e318c3b3',
    'boltz.data.parse.a3m': '2399c3d7a918556d4d3ca78b10c9bb2381a7110aed664f5b16dc70f3dc262a2d',
    'boltz.data.parse.schema': 'c0dae4c89c4c4a22175a433b5a0c68860329d2a292c76224328bdde19b73b743',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref(path):
    return {'path': str(path), 'sha256': sha(path)}


def sequence_sha(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def inventory(root):
    result = {}
    for p in sorted(root.rglob('*')):
        if p.is_symlink():raise ValueError('Linked native feature file')
        if p.is_file():result[str(p.relative_to(root))] = {'sha256': sha(p), 'bytes': p.stat().st_size}
    return result


def array_hash(array):
    """Hash every named field, shape and dtype without structured-array padding."""
    import numpy as np
    h = hashlib.sha256()
    h.update(json.dumps({'shape': array.shape, 'dtype': array.dtype.descr if array.dtype.names else array.dtype.str}, sort_keys=True).encode())
    if array.dtype.hasobject:raise ValueError('Object array is forbidden in native features')
    if array.dtype.names:
        for name in array.dtype.names:
            h.update(name.encode());h.update(array_hash(array[name]).encode())
    else:
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def normalized_metadata(data, record_id):
    result = copy.deepcopy(data)
    records = result.get('records') if 'records' in result else [result]
    for record in records:
        if record.get('id') != record_id:raise ValueError('Unexpected native record identifier')
        record['id'] = '{record}'
        for chain in record.get('chains', []):
            value = chain.get('msa_id')
            if isinstance(value, str):
                prefix = record_id + '_'
                if not value.startswith(prefix):raise ValueError('Foreign MSA record link')
                chain['msa_id'] = '{record}_' + value[len(prefix):]
    return result


def feature_content(root, record_id):
    """Only record/file identifiers are normalized; all molecular array data remain exact."""
    import numpy as np
    arrays, other = {}, {}
    for p in sorted(root.rglob('*')):
        if not p.is_file():continue
        relative = str(p.relative_to(root))
        key = relative.replace(record_id, '{record}')
        if key in arrays or key in other:raise ValueError('Feature identifier normalization collision')
        if p.suffix == '.npz':
            with np.load(p, allow_pickle=False) as loaded:
                arrays[key] = {}
                for name in sorted(loaded.files):
                    try:
                        arrays[key][name] = array_hash(loaded[name])
                    except ValueError as exc:
                        # Upstream serializes optional pocket=None as an object NPY.
                        # Preserve exact serialized bytes; never unpickle object features.
                        if name != 'pocket' or 'Object arrays' not in str(exc):raise
                        with zipfile.ZipFile(p) as archive:
                            raw = archive.read(name + '.npy')
                        arrays[key][name] = hashlib.sha256(b'opaque_native_pocket_npy:' + raw).hexdigest()
        elif p.suffix == '.json':
            value = normalized_metadata(json.loads(p.read_text()), record_id)
            other[key] = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        else:
            other[key] = sha(p)
    return arrays, other


def audit(case_id, input_path, prepared_root, source_panel):
    import numpy as np
    if sha(source_panel) != SOURCE_PANEL_SHA:raise ValueError('Frozen source panel changed')
    panel = json.loads(source_panel.read_text())
    case = next(r for r in panel['cases'] if r['case_id'] == case_id)
    original_path = source_panel.parent / case['input_path']
    if sha(original_path) != case['input_sha256']:raise ValueError('Original case input changed')
    original = json.loads(original_path.read_text());actual = json.loads(input_path.read_text())
    a3m_path = Path(actual['sequences'][0]['protein']['msa'])
    expected = copy.deepcopy(original);expected['sequences'][0]['protein']['msa'] = str(a3m_path)
    if actual != expected:raise ValueError('Derived input changes more than protein MSA path')
    protein = actual['sequences'][0]['protein']['sequence'];rna = actual['sequences'][1]['rna']['sequence']
    if sequence_sha(protein) != case['rt_sha256'] or sequence_sha(rna) != case['rna_sha256']:
        raise ValueError('Frozen molecular sequence mismatch')
    if importlib.metadata.version('boltz') != '2.2.1':raise ValueError('Wrong native Boltz version')
    package = Path(next(iter(importlib.util.find_spec('boltz').submodule_search_locations)))
    paths = {'boltz.main': package / 'main.py', 'boltz.data.parse.a3m': package / 'data/parse/a3m.py', 'boltz.data.parse.schema': package / 'data/parse/schema.py'}
    if {k: sha(p) for k, p in paths.items()} != NATIVE_SOURCE_SHA:raise ValueError('Native parser source mismatch')
    from boltz.data.parse.a3m import parse_a3m
    from boltz.data import const
    prepared_path = prepared_root / 'prepared.json';prepared = json.loads(prepared_path.read_text())
    record_id = input_path.stem
    processed = prepared_root / ('boltz_results_' + record_id) / 'processed'
    if prepared['input_sha256'] != sha(input_path) or prepared['processed_files'] != inventory(processed) or prepared['processed_manifest_sha256'] != sha(processed / 'manifest.json'):
        raise ValueError('CPU-prepared native input/features changed')
    records = json.loads((processed / 'manifest.json').read_text())['records']
    if len(records) != 1 or records[0]['id'] != record_id:raise ValueError('Wrong native prepared record')
    chains = {c['chain_name']: c for c in records[0]['chains']}
    if set(chains) != {'A', 'B'} or chains['A']['mol_type'] != 0 or chains['B']['mol_type'] != 2 or chains['A']['num_residues'] != len(protein) or chains['B']['num_residues'] != len(rna) or chains['A']['msa_id'] != record_id + '_0' or chains['B']['msa_id'] != -1:
        raise ValueError('Native chain/MSA mapping differs from frozen molecules')
    with np.load(processed / 'structures' / (record_id + '.npz'), allow_pickle=False) as structure:
        native_chains = {str(c['name']): c for c in structure['chains']}
        if set(native_chains) != {'A', 'B'}:raise ValueError('Native structure chain set changed')
        for name, sequence, token_map in (('A', protein, const.prot_letter_to_token), ('B', rna, const.rna_letter_to_token)):
            chain = native_chains[name];start = int(chain['res_idx']);count = int(chain['res_num'])
            tokens = structure['residues'][start:start + count]['res_type']
            expected_tokens = [const.token_ids[token_map[c]] for c in sequence]
            if count != len(sequence) or not np.array_equal(tokens, expected_tokens):
                raise ValueError('Native structure residue tokens differ from frozen protein/RNA')
    rows = [s.strip() for s in a3m_path.read_text().splitlines() if s.strip() and not s.startswith('>')]
    if not rows or rows[0] != protein:raise ValueError('A3M query is not exact full protein')
    seen, unique = set(), []
    for row in rows:
        key = row.replace('-', '').upper()
        if key not in seen:seen.add(key);unique.append(row)
    native = parse_a3m(a3m_path, taxonomy=None, max_seqs=8192)
    if len(native.sequences) != len(unique):raise ValueError('Native parser omitted unexpected rows')
    for row, seq in zip(unique, native.sequences):
        tokens = [const.token_ids[const.prot_letter_to_token[c]] for c in row if not c.islower()]
        actual_tokens = native.residues[int(seq['res_start']):int(seq['res_end'])]
        if len(actual_tokens) != len(protein) or not np.array_equal(actual_tokens, np.asarray(tokens, dtype=actual_tokens.dtype)):
            raise ValueError('Native residue tokens differ from A3M')
        deletions = [];count = 0;position = 0
        for c in row:
            if c.islower():count += 1;continue
            if count:deletions.append((position, count));count = 0
            position += 1
        if count:raise ValueError('Native parser would discard a terminal insertion')
        actual_del = native.deletions[int(seq['del_start']):int(seq['del_end'])]
        if not np.array_equal(actual_del, np.asarray(deletions, dtype=actual_del.dtype)):
            raise ValueError('Native insertion/deletion features differ')
    msa_path = processed / 'msa' / (record_id + '_0.npz')
    with np.load(msa_path, allow_pickle=False) as loaded:
        if any(not np.array_equal(loaded[n], getattr(native, n)) for n in ('sequences', 'residues', 'deletions')):
            raise ValueError('Processed MSA differs from direct native parser')
    arrays, other = feature_content(processed, record_id)
    return {'schema_version': 'retro_gan.boltz_native_features.v1', 'status': 'native_protein_MSA_parser_verified', 'case_id': case_id, 'audit_implementation_sha256': sha(__file__), 'source_sha256': NATIVE_SOURCE_SHA, 'source_panel_sha256': SOURCE_PANEL_SHA, 'prepared_receipt_sha256': sha(prepared_path), 'input_sha256': sha(input_path), 'original_input_sha256': sha(original_path), 'A3M_sha256': sha(a3m_path), 'processed_MSA_path': str(msa_path), 'processed_MSA_sha256': sha(msa_path), 'raw_A3M_rows': len(rows), 'native_deduplicated_rows': len(unique), 'query_columns': len(protein), 'native_deletion_records': len(native.deletions), 'protein_chain_native_MSA_id': chains['A']['msa_id'], 'RNA_chain_native_MSA_id': chains['B']['msa_id'], 'all_native_residue_tokens_match_A3M': True, 'all_insertion_deletion_features_match_A3M': True, 'processed_MSA_matches_direct_native_parser': True, 'molecular_identity': {'protein_sha256': sequence_sha(protein), 'rna_sha256': sequence_sha(rna), 'protein_length': len(protein), 'rna_length': len(rna)}, 'processed_array_content_sha256': arrays, 'normalized_nonarray_features_sha256': other, 'processed_files': prepared['processed_files'], 'prediction_performed': False, 'native_polymer_residue_tokens_match_input': True, 'opaque_object_feature_policy': 'Native optional pocket NPY compared byte-for-byte without unpickling; all other arrays typed/shape/content hashed', 'query_only': len(unique) == 1}


def compare_gates(source, derived):
    for gate in (source, derived):
        if gate.get('status') != 'native_protein_MSA_parser_verified' or gate.get('audit_implementation_sha256') != sha(__file__) or gate.get('source_sha256') != NATIVE_SOURCE_SHA:
            raise ValueError('Unreviewed/incomplete native feature attestation')
    for key in ('case_id', 'molecular_identity', 'A3M_sha256', 'processed_array_content_sha256', 'normalized_nonarray_features_sha256'):
        if source[key] != derived[key]:raise ValueError('Native molecular feature difference: ' + key)


def reuse(case_id, source_input, source_root, source_attestation, source_old_gate, source_execution, derived_input, derived_root, derived_gate):
    s = json.loads(source_attestation.read_text());d = json.loads(derived_gate.read_text());compare_gates(s, d)
    for gate, inp, root in ((s, source_input, source_root), (d, derived_input, derived_root)):
        if gate['case_id'] != case_id or gate['input_sha256'] != sha(inp) or gate['prepared_receipt_sha256'] != sha(root / 'prepared.json'):
            raise ValueError('Gate/input/prepared reuse binding changed')
        processed = root / ('boltz_results_' + inp.stem) / 'processed'
        if gate['processed_files'] != inventory(processed):raise ValueError('Attested features changed')
        arrays, other = feature_content(processed, inp.stem)
        if arrays != gate['processed_array_content_sha256'] or other != gate['normalized_nonarray_features_sha256']:
            raise ValueError('Attested array content changed')
    e = json.loads(source_execution.read_text())
    if case_id != 'train_a9d3ec82f5a81610' or e.get('settings_sha256') != '8c592f2023e6e57bf0e21520e86500f50270a90ab91efa5d73439bd2b128e8f9' or e.get('cache', {}).get('checkpoint_sha256') != '090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1' or e.get('source_sha256') != {'boltz.main': NATIVE_SOURCE_SHA['boltz.main'], 'offline_runner': 'babdcda3456766bfd0d898843970a78708474053eecdb4c93b8de28afd1ca567'} or e.get('seed') != 17 or e.get('sample_rank') != 0:
        raise ValueError('Reuse must preserve the one approved calibration model/settings/sample')
    if e.get('status') != 'completed' or e['input_sha256'] != sha(source_input) or e['prepared_receipt_sha256'] != sha(source_root / 'prepared.json') or e.get('native_msa_gate_sha256') != sha(source_old_gate):
        raise ValueError('Original prediction is not complete/bound; preserve failure without qualifying reuse')
    for relative, record in e['artifacts'].items():
        if sha(source_root / relative) != record['sha256']:raise ValueError('Original prediction artifact changed')
    return {'schema_version': 'retro_gan.boltz_feature_reuse.v1', 'status': 'native_features_equivalent_original_draw_preserved', 'case_id': case_id, 'audit_implementation_sha256': sha(__file__), 'source_input': ref(source_input), 'source_prepared': ref(source_root / 'prepared.json'), 'source_gate': ref(source_old_gate), 'source_native_feature_attestation': ref(source_attestation), 'source_execution': ref(source_execution), 'derived_input': ref(derived_input), 'derived_prepared': ref(derived_root / 'prepared.json'), 'derived_gate': ref(derived_gate), 'molecular_identity': s['molecular_identity'], 'A3M_sha256': s['A3M_sha256'], 'source_array_content_sha256': s['processed_array_content_sha256'], 'derived_array_content_sha256': d['processed_array_content_sha256'], 'full_processed_arrays_equal': True, 'nonarray_molecular_files_equal': True, 'allowed_differences': ['input path', 'record identifier metadata'], 'no_new_prediction': True}


def main():
    p = argparse.ArgumentParser(description=__doc__);p.add_argument('--case-id', required=True);p.add_argument('--input', type=Path, required=True);p.add_argument('--prepared-root', type=Path, required=True);p.add_argument('--source-panel', type=Path, default=Path('data/structure_reference/boltz_panel_v1/manifest.json'));p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():raise ValueError('Native feature attestation already exists')
    a.output.write_text(json.dumps(audit(a.case_id, a.input, a.prepared_root, a.source_panel), indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':main()
