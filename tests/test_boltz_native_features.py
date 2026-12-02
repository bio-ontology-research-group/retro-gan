import json
import numpy as np
import pytest
from retro_gan.data import boltz_native_features as m


def feature_fixture(root, name, coordinate=1.):
    (root / 'structures').mkdir(parents=True)
    np.savez(root / 'structures' / (name + '.npz'), coords=np.array([[coordinate, 2., 3.]], dtype=np.float32), pocket=None)
    (root / 'records').mkdir()
    record = {'id': name, 'chains': [{'chain_name': 'A', 'msa_id': name + '_0'}, {'chain_name': 'B', 'msa_id': -1}]}
    (root / 'manifest.json').write_text(json.dumps({'records': [record]}))
    (root / 'records' / (name + '.json')).write_text(json.dumps(record))


def test_native_feature_comparison_permits_only_record_metadata_changes(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    feature_fixture(a, 'old');feature_fixture(b, 'new')
    aa, ao = m.feature_content(a, 'old');ba, bo = m.feature_content(b, 'new')
    assert aa == ba and ao == bo
    def gate(arrays, other):
        return {'status': 'native_protein_MSA_parser_verified', 'audit_implementation_sha256': m.sha(m.__file__), 'source_sha256': m.NATIVE_SOURCE_SHA, 'case_id': 'same', 'molecular_identity': {'protein_sha256': 'p', 'rna_sha256': 'r'}, 'A3M_sha256': 'a3m', 'processed_array_content_sha256': arrays, 'normalized_nonarray_features_sha256': other}
    m.compare_gates(gate(aa, ao), gate(ba, bo))
    np.savez(b / 'structures/new.npz', coords=np.array([[9., 2., 3.]], dtype=np.float32), pocket=None)
    ba, bo = m.feature_content(b, 'new')
    with pytest.raises(ValueError, match='processed_array'):
        m.compare_gates(gate(aa, ao), gate(ba, bo))


def test_structured_array_padding_not_used_as_molecular_feature():
    dtype = np.dtype({'names': ['a', 'b'], 'formats': ['i1', 'i4'], 'offsets': [0, 4], 'itemsize': 8})
    a = np.zeros(2, dtype=dtype);b = np.zeros(2, dtype=dtype)
    b.view('u1')[:] = 255
    a['a'] = b['a'] = 3;a['b'] = b['b'] = 7
    assert a.tobytes() != b.tobytes()
    assert m.array_hash(a) == m.array_hash(b)
    b['b'][0] += 1
    assert m.array_hash(a) != m.array_hash(b)


def test_foreign_record_link_rejected():
    with pytest.raises(ValueError, match='Foreign MSA'):
        m.normalized_metadata({'id': 'old', 'chains': [{'msa_id': 'foreign_0'}]}, 'old')


def test_generic_worker_preserves_frozen_native_sampling_command():
    import importlib.util
    from pathlib import Path
    root = Path(__file__).parents[1]
    modules = []
    for name in ['run_boltz_case', 'run_boltz_training_msa_case']:
        spec = importlib.util.spec_from_file_location(name, root / 'scripts' / (name + '.py'))
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module);modules.append(module)
    settings = json.loads((root / 'configs/joint_codesign/boltz_prediction_v1.json').read_text())
    assert modules[0].prediction_command('input', 'cache', 'out', settings) == modules[1].prediction_command('input', 'cache', 'out', settings)
