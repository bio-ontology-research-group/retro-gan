"""Offline input/inventory integrity checks, without model weights or a GPU."""
import importlib.util
import json
from pathlib import Path
import pytest


def module(name):
    path=Path(__file__).resolve().parents[1]/'scripts'/f'{name}.py'
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result

runner=module('run_boltz_case')
panel=module('run_boltz_panel')


def test_prepared_inventory_rejects_changed_referenced_file(tmp_path):
    (tmp_path/'manifest.json').write_text('{"records":[]}')
    (tmp_path/'structures').mkdir()
    target=tmp_path/'structures/example.npz';target.write_bytes(b'original')
    receipt={'processed_manifest_sha256':runner.sha(tmp_path/'manifest.json'),'processed_files':runner.prepared_inventory(tmp_path)}
    runner.verify_prepared(tmp_path,receipt)
    target.write_bytes(b'tampered')
    with pytest.raises(ValueError,match='inventory changed'):runner.verify_prepared(tmp_path,receipt)


def test_prepared_inventory_rejects_extra_missing_and_symlink(tmp_path):
    (tmp_path/'manifest.json').write_text('{}')
    receipt={'processed_manifest_sha256':runner.sha(tmp_path/'manifest.json'),'processed_files':runner.prepared_inventory(tmp_path)}
    extra=tmp_path/'extra';extra.write_text('new')
    with pytest.raises(ValueError):runner.verify_prepared(tmp_path,receipt)
    extra.unlink();extra.symlink_to(tmp_path/'manifest.json')
    with pytest.raises(ValueError,match='Linked'):runner.prepared_inventory(tmp_path)
    extra.unlink();(tmp_path/'manifest.json').unlink()
    with pytest.raises(ValueError,match='manifest missing'):runner.verify_prepared(tmp_path,receipt)


def test_only_untemplated_canonical_binary_inputs(tmp_path):
    path=tmp_path/'input.yaml'
    data={'version':1,'sequences':[{'protein':{'id':'A','sequence':'ACDE','msa':'empty'}},{'rna':{'id':'B','sequence':'ACGU'}}]}
    path.write_text(json.dumps(data));runner.validate_input(path)
    data['templates']=[];path.write_text(json.dumps(data))
    with pytest.raises(ValueError):runner.validate_input(path)
    del data['templates'];data['sequences'].reverse();path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='Protein must'):runner.validate_input(path)


def test_panel_binds_frozen_input_bytes(tmp_path):
    source=tmp_path/'case.yaml';source.write_text('{}')
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps({'cases':[{'case_id':'a','input_path':'case.yaml','input_sha256':runner.sha(source)}]}))
    assert panel.cases(manifest)[0]['case_id']=='a'
    source.write_text('{"tampered":1}')
    with pytest.raises(ValueError,match='checksum'):panel.cases(manifest)


def test_atomic_receipt_update(tmp_path):
    path=tmp_path/'execution.json';runner.write(path,{'status':'running'})
    assert json.loads(path.read_text())['status']=='running'
    runner.write(path,{'status':'failed'})
    assert json.loads(path.read_text())['status']=='failed'
    assert not path.with_name(path.name+'.writing').exists()


def test_prediction_records_attempt_before_model_failure(tmp_path,monkeypatch):
    """An interrupted model call already has a durable running receipt."""
    import sys
    import types
    input_path=tmp_path/'case.yaml'
    input_path.write_text(json.dumps({'version':1,'sequences':[{'protein':{'id':'A','sequence':'ACD','msa':'empty'}},{'rna':{'id':'B','sequence':'ACGU'}}]}))
    settings=tmp_path/'settings.json'
    settings.write_text(json.dumps({'seed':17,'diffusion_samples':1,'rank':0,'recycling_steps':3,'sampling_steps':200,'step_scale':1.5,'num_workers':2}))
    output=tmp_path/'case';processed=output/'boltz_results_case/processed';processed.mkdir(parents=True)
    (processed/'manifest.json').write_text('{"records":[]}')
    upstream=types.ModuleType('boltz.main');upstream.__file__=str(input_path)
    upstream.urllib=types.SimpleNamespace(request=types.SimpleNamespace(urlretrieve=None))
    def fail_model(**kwargs):
        assert json.loads((output/'execution.json').read_text())['status']=='running'
        raise RuntimeError('synthetic model failure')
    upstream.cli=types.SimpleNamespace(main=fail_model)
    boltz=types.ModuleType('boltz');boltz.main=upstream
    monkeypatch.setitem(sys.modules,'boltz',boltz);monkeypatch.setitem(sys.modules,'boltz.main',upstream)
    props=types.SimpleNamespace(name='A100',total_memory=40_000_000_000,uuid='GPU-test')
    cuda=types.SimpleNamespace(is_available=lambda:True,device_count=lambda:1,get_device_properties=lambda _:props,reset_peak_memory_stats=lambda:None,max_memory_allocated=lambda:123,max_memory_reserved=lambda:456)
    monkeypatch.setitem(sys.modules,'torch',types.SimpleNamespace(cuda=cuda,set_num_threads=lambda _:None))
    monkeypatch.setattr(runner.importlib.metadata,'version',lambda _: '2.2.1')
    monkeypatch.setattr(runner,'cache_check',lambda _: {})
    source={'boltz.main':runner.sha(input_path),'offline_runner':runner.sha(runner.__file__)}
    receipt={'input_sha256':runner.sha(input_path),'settings_sha256':runner.sha(settings),'source_sha256':source,'processed_manifest_sha256':runner.sha(processed/'manifest.json'),'processed_files':runner.prepared_inventory(processed)}
    runner.write(output/'prepared.json',receipt)
    monkeypatch.setattr(sys,'argv',['runner','--phase','predict','--cache',str(tmp_path),'--input',str(input_path),'--output',str(output),'--settings',str(settings)])
    with pytest.raises(RuntimeError,match='synthetic model failure'):runner.main()
    final=json.loads((output/'execution.json').read_text())
    assert final['status']=='failed'
    assert final['peak_gpu_reserved_bytes']==456
    assert final['precision_runtime_observed'] is False
    with pytest.raises(ValueError,match='already attempted'):runner.main()
