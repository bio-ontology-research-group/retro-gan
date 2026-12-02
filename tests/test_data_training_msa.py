import pytest
from retro_gan.data.training_msa import aligned_a3m, depth_statistics


def test_real_backtrace_preserves_lowercase_insertions_and_local_end_gaps():
    query = 'ACDEFGH'
    target = 'QQCDWYEFZZ'
    result = aligned_a3m(query, target, 2, 5, 3, 8, 'CD--EF', 'CDWYEF')
    assert result == '-CDwyEF--'
    assert result.replace('-', '').upper() == target[2:8]
    with pytest.raises(ValueError, match='recover exact'):
        aligned_a3m(query, target, 2, 5, 3, 8, 'CD--EF', 'CDWYEW')


def test_gap_lengths_and_invalid_endpoint_rejected():
    assert aligned_a3m('ACDE', 'ACE', 1, 4, 1, 3, 'ACDE', 'AC-E') == 'AC-E'
    with pytest.raises(ValueError, match='endpoint'):
        aligned_a3m('ACDE', 'ACE', 0, 4, 1, 3, 'ACDE', 'AC-E')


def test_neff_shared_coverage_prevents_short_overlap_inflation():
    stats = depth_statistics(['ACDEFGHI', 'ACDE----', '----FGHI'])
    assert stats['neighbor_counts'] == [3, 2, 2]
    assert stats['neff'] == pytest.approx(1 / 3 + 1 / 2 + 1 / 2)
    assert stats['per_column_nongap_depth'] == [2] * 8
    stats = depth_statistics(['ACDEFGHI', 'ACD-----'])
    assert stats['neighbor_counts'] == [1, 1]
    assert stats['neff'] == 2


def test_calibration_runner_keeps_exact_prediction_command():
    import importlib.util
    from pathlib import Path
    import json
    root = Path(__file__).parents[1]
    modules = []
    for name in ['run_boltz_case', 'run_boltz_msa_calibration']:
        spec = importlib.util.spec_from_file_location(name, root / 'scripts' / (name + '.py'))
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module);modules.append(module)
    settings = json.loads((root / 'configs/joint_codesign/boltz_prediction_v1.json').read_text())
    assert modules[0].prediction_command('input.yaml', 'cache', 'output', settings) == modules[1].prediction_command('input.yaml', 'cache', 'output', settings)


def test_calibration_input_changes_only_protein_msa(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    import json
    spec = importlib.util.spec_from_file_location('calibration', Path(__file__).parents[1] / 'scripts/run_boltz_msa_calibration.py')
    m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    original = {'version': 1, 'sequences': [{'protein': {'id': 'A', 'sequence': 'ACDE', 'msa': 'empty'}}, {'rna': {'id': 'B', 'sequence': 'ACGU'}}]}
    frozen = tmp_path / 'original.json';frozen.write_text(json.dumps(original))
    monkeypatch.setattr(m, 'PILOT_INPUT', frozen);monkeypatch.setattr(m, 'msa_identity', lambda: {})
    original['sequences'][0]['protein']['msa'] = str(m.MSA_ROOT / 'protein.a3m')
    candidate = tmp_path / 'candidate.json';candidate.write_text(json.dumps(original))
    assert m.validate_input(candidate) == original
    original['sequences'][1]['rna']['sequence'] = 'ACGA';candidate.write_text(json.dumps(original))
    with pytest.raises(ValueError, match='exact frozen'):
        m.validate_input(candidate)
