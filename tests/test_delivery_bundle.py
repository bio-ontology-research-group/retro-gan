import importlib.util
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('bundle', Path(__file__).parents[1] / 'scripts/build_study_bundle.py')
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


def test_allowlist_excludes_source_genomes_and_contains_twelve_licensed_adapters():
    paths = bundle.artifact_paths()
    assert len([p for p in paths if p.endswith('adapter_model.safetensors')]) == 12
    assert len([p for p in paths if p.endswith('MODEL_LICENSE.txt')]) == 12
    assert not any('selected_loci.jsonl' in p or p.startswith('data/raw/') or 'optimizer' in p for p in paths)
    assert len([p for p in paths if p.endswith('/generated.fasta')]) == 5
    assert 'outputs/generator-precision-audit-full5518-v1/paired_scores.jsonl' in paths
    assert 'data/results/ibex_generator_fp32_56930848/likelihood/shuffled_likelihoods.jsonl' in paths


def test_paths_reject_traversal_and_symlinks(tmp_path):
    for path in ('../secret', '/secret', 'a/../../secret'):
        with pytest.raises(ValueError): bundle.safe_file(tmp_path, path)
    (tmp_path / 'real').mkdir()
    (tmp_path / 'link').symlink_to(tmp_path / 'real', target_is_directory=True)
    with pytest.raises(ValueError): bundle.safe_file(tmp_path, 'link/file')


def test_copy_manifest_matches_and_retains_receipts(tmp_path):
    source = tmp_path / 'source'; source.mkdir()
    (source / 'receipt.json').write_text('{"original": "/historical/location"}\n')
    files, missing = bundle.inventory(source, {'receipt.json'})
    assert not missing
    destination = tmp_path / 'bundle'
    bundle.build(source, destination, files, {'commit': 'test'}, 'readme', [{'path': 'large.tsv', 'sha256': 'abc'}])
    assert (source / 'receipt.json').read_bytes() == (destination / 'receipt.json').read_bytes()
    manifest = json.loads((destination / 'MANIFEST.json').read_text())
    assert len(manifest['files']) == 4
    for entry in manifest['files']:
        path = destination / entry['path']
        assert bundle.sha(path) == entry['sha256']
        assert path.stat().st_size == entry['bytes']
    with pytest.raises(ValueError): bundle.build(source, destination, files, {}, '')


def test_changed_source_is_not_published(tmp_path):
    source = tmp_path / 'source'; source.mkdir()
    (source / 'file').write_text('original')
    files, _ = bundle.inventory(source, {'file'})
    (source / 'file').write_text('changed')
    destination = tmp_path / 'bundle'
    with pytest.raises(ValueError, match='changed while packaging'):
        bundle.build(source, destination, files, {}, '')
    assert not destination.exists()
