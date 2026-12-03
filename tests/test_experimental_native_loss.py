"""Alignment/split integrity for supplementary native-loss evaluation, no model calls."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

spec=importlib.util.spec_from_file_location('native_loss',Path(__file__).parents[1]/'scripts/evaluate_experimental_rfd4_native_loss.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def cases():
    return [{'case_id':name,'evaluation_group':'system:'+name,'split':split}for name,split in sorted(m.study.ASSIGNMENTS.items())]


def scores(shift=0):
    rows=[]
    for c in cases():
        seed=int(hashlib.sha256(c['case_id'].encode()).hexdigest()[:8],16)
        grid=[{'noise_time':t,'noise_seed':(seed+j)%2**32,'native_optimized_loss':2.+shift,
            'native_loss_terms':{'joint':2.+shift},'optimized_terms':['joint'],
            'polymer_modality_diagnostics':{'protein':{'coordinate':1.+shift},'rna':{'coordinate':3.+shift}}}for j,t in enumerate(m.engine.PROTOCOL['validation_time_grid'])]
        rows.append({**c,'native_optimized_loss':2.+shift,'native_loss_terms':{'joint':2.+shift},
            'optimized_terms':['joint'],'polymer_modality_diagnostics':grid[0]['polymer_modality_diagnostics'],
            'noise_grid_results':grid})
    return {'cases':rows,'selection_loss':2.+shift}


def test_paired_differences_preserve3_1_1_and_exposed_group_scope():
    result=m.compare_scores(scores(),scores(-.25),cases())
    assert result['macro_group_means']['evaluation']['independent_system_groups']==1
    assert {k:v['independent_system_groups']for k,v in result['macro_group_means'].items()}=={'train':3,'validation':1,'evaluation':1,'all_five_descriptive':5}
    assert all(r['adapted_minus_pristine']==-.25 for r in result['cases'])
    assert result['macro_group_means']['evaluation']['polymer_diagnostic_mean_differences']['rna']['coordinate']==-.25
    assert not result['selection_or_hyperparameter_update_allowed']


@pytest.mark.parametrize('change',['missing','duplicate','group','time','seed','nonfinite','mean'])
def test_reject_misaligned_or_incomplete_native_results(change):
    altered=scores()
    if change=='missing':altered['cases'].pop()
    elif change=='duplicate':altered['cases'][-1]=copy.deepcopy(altered['cases'][0])
    elif change=='group':altered['cases'][0]['evaluation_group']='other'
    elif change=='time':altered['cases'][0]['noise_grid_results'][0]['noise_time']=.99
    elif change=='seed':altered['cases'][0]['noise_grid_results'][0]['noise_seed']=0
    elif change=='nonfinite':altered['cases'][0]['noise_grid_results'][0]['native_optimized_loss']=float('nan')
    else:altered['cases'][0]['native_optimized_loss']=9.
    with pytest.raises(ValueError):m.compare_scores(scores(),altered,cases())


def test_combined_manifest_does_not_move_Eco8_to_training(tmp_path,monkeypatch):
    original=tmp_path/'original.json';original.write_text('{"unchanged":true}\n');before=original.read_bytes()
    validator=tmp_path/'validator.py';validator.write_text('def verify_selected_adapter(*a,**k): raise ValueError("interim25 forbidden")\n')
    rows=cases();monkeypatch.setattr(m,'original_cases',lambda *a:({'release':{'fixed':True}},copy.deepcopy(rows)))
    output=tmp_path/'evaluation';m.prepare(SimpleNamespace(prepared=original,prepared_sha256=m.file_sha(original),selection_validator=validator,output=output))
    combined,_,returned=m.validate_combined(output/'manifest.json',m.file_sha(output/'manifest.json'))
    assert original.read_bytes()==before
    assert next(r for r in returned if r['case_id']=='Eco8')['split']=='evaluation'
    assert len(returned)==5 and not combined['training_manifest_changed']
    combined['cases'][-1]['split']='train';(output/'manifest.json').write_text(json.dumps(combined))
    with pytest.raises(ValueError,match='scope'):m.validate_combined(output/'manifest.json',m.file_sha(output/'manifest.json'))


def test_final_validator_rejects_interim_before_importing_model(tmp_path,monkeypatch):
    original=tmp_path/'manifest.json';original.write_text('{}')
    selection=tmp_path/'selection.json';selection.write_text('{}')
    approval=tmp_path/'approval.json';approval.write_text(json.dumps({'status':'parent_approved_final_experimental_native_loss_evaluation','evaluation_manifest_sha256':'a'*64,'selection_sha256':m.file_sha(selection),'implementation_sha256':m.file_sha(m.__file__),'no_selection_on_evaluation':True}))
    monkeypatch.setattr(m,'validate_combined',lambda *a:({'unchanged_release':{'fixed':True},'selection_validator':{},'original_prepared_manifest':{'sha256':'original'}},original,cases()))
    monkeypatch.setattr(m.engine,'verify_release',lambda *a:{'fixed':True})
    def reject(*a):raise ValueError('interim25 forbidden by shared selected-adapter validator')
    monkeypatch.setattr(m,'load_selection_validator',lambda *a:reject)
    args=SimpleNamespace(manifest=original,manifest_sha256='a'*64,selection=selection,selection_sha256=m.file_sha(selection),parent_approval=approval,parent_approval_sha256=m.file_sha(approval),source=tmp_path,bundle=tmp_path,output=tmp_path/'nevercreated')
    with pytest.raises(ValueError,match='interim25'):m.run(args)
    assert not args.output.exists()


def test_source_reference_survives_project_relocation(tmp_path,monkeypatch):
    local=tmp_path/'workstation';remote=tmp_path/'remote_project'
    relative=Path('src/retro_gan/models/joint_rfd4_training.py')
    for root in [local,remote]:
        p=root/relative;p.parent.mkdir(parents=True);p.write_text('identical pinned source\n')
    monkeypatch.chdir(local)
    binding=m.ref((local/relative).resolve())
    assert binding['path']==str(relative) and not Path(binding['path']).is_absolute()
    monkeypatch.chdir(remote)
    assert m.study.checked(binding).resolve()==(remote/relative).resolve()
    (remote/relative).write_text('tampered source\n')
    with pytest.raises(ValueError,match='Changed'):m.study.checked(binding)
