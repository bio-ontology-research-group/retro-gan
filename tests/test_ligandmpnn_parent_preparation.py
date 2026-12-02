import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('parent_preparation', Path(__file__).parents[1] / 'scripts/prepare_rfd3_seed17_ligandmpnn.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def test_portable_derivative_changes_only_three_paths():
    original = {k: m.ORIGINAL_PREFIX + 'outputs/source/' + k for k in ('structure_path', 'execution_receipt_path', 'dispatch_receipt_path')}
    original.update(sequence='ACGU', seed=17, structure_sha256='unchanged', nested={'valid': True})
    derived, changes = m.portable_parent(original)
    assert set(changes) == {'structure_path', 'execution_receipt_path', 'dispatch_receipt_path'}
    for key in original:
        if key not in changes:assert derived[key] == original[key]
    assert original['structure_path'].startswith(m.ORIGINAL_PREFIX)
    derived['nested']['valid'] = False
    assert original['nested']['valid'] is True


def test_unknown_or_traversing_host_path_rejected():
    original = {k: m.ORIGINAL_PREFIX + 'outputs/file' for k in ('structure_path', 'execution_receipt_path', 'dispatch_receipt_path')}
    original['structure_path'] = '/other/host/file'
    with pytest.raises(ValueError):m.portable_parent(original)
    original['structure_path'] = m.ORIGINAL_PREFIX + '../foreign'
    with pytest.raises(ValueError):m.portable_parent(original)
