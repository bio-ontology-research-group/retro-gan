"""Fixed membership, disabled prerequisites and no-retry failure accounting."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

spec=importlib.util.spec_from_file_location('rfd3chunks',Path(__file__).parents[1]/'scripts/hpc/run_matched_rfd3_chunk.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

BINDINGS={'production_snapshot_manifest':{'path':'snapshot/SHA256SUMS','sha256':'s'*64},
          'production_wrapper':{'path':'snapshot/scripts/run_rfd3_motif_zero_production.py','sha256':'p'*64},
          'addendum':{'path':'addendum.json','sha256':'a'*64}}


def fixture():
    ids=sorted(mod.REUSED)+[str(i) for i in range(46)]
    dispatch={'attempts':[{'backend':'rfd3na','output_key':str(i),'attempt':{'attempt_id':key,'mode':'joint' if i<32 else 'protein_only' if i<40 else 'rna_only','seed':17 if i<32 else 2283418521+i}} for i,key in enumerate(ids)]}
    for i,lengths in [(2,(467,225)),(3,(585,129))]:
        dispatch['attempts'][i]['attempt'].update(attempt_id=['length_70f90a018237c35e:rfd3na_unchanged:joint:23','length_a3466609b01fd31f:rfd3na_unchanged:joint:23'][i-2],seed=23,rt_length=lengths[0],rna_length=lengths[1])
    for i,r in enumerate(dispatch['attempts']):
        if i>=32:r['attempt'].update(rt_length=585 if i==32 else 300,rna_length=225 if i==40 else 100)
    rows=[r for r in dispatch['attempts'] if r['backend']=='rfd3na' and r['attempt']['attempt_id'] not in mod.REUSED]
    return dispatch,{'status':'registered_and_ready_for_separate_GPU_review','planned_sha256':mod.PLAN_SHA,
        'optimization_addendum_sha256':BINDINGS['addendum']['sha256'],'implementation_sha256':BINDINGS['production_wrapper']['sha256'],
        'original_draws_registered':sorted(mod.REUSED),'native_sampling_called':False,'remaining_draws':46,'draws':rows}


def test_fixed46_preserves_monomer_seeds_and_rejects_missing_duplicate():
    dispatch,registered=fixture();chunks=mod.chunks_for(dispatch,registered,BINDINGS['production_wrapper']['sha256'],BINDINGS['addendum']['sha256'])
    assert list(map(len,chunks))==[4]*11+[2]
    assert chunks[0][:2]==['length_70f90a018237c35e:rfd3na_unchanged:joint:23','length_a3466609b01fd31f:rfd3na_unchanged:joint:23']
    assert chunks[0][2:]==['30','38']
    assert len(set(sum(chunks,[])))==46 and not mod.REUSED.intersection(sum(chunks,[]))
    mono=[r['attempt'] for r in registered['draws'] if r['attempt']['mode']!='joint']
    assert len(mono)==16 and all(r['seed'] not in [17,23,41,59] for r in mono)
    registered['draws'][-1]=registered['draws'][0]
    with pytest.raises(ValueError):mod.chunks_for(dispatch,registered,BINDINGS['production_wrapper']['sha256'],BINDINGS['addendum']['sha256'])


def test_missing_prerequisites_do_not_create_output(tmp_path):
    out=tmp_path/'chunks'
    with pytest.raises((ValueError,FileNotFoundError)):
        mod.build(SimpleNamespace(registered=tmp_path/'absent',cpu_validation=tmp_path/'absent',parent_activation=tmp_path/'absent',runtime_bindings=tmp_path/'absent',output=out))
    assert not out.exists()


def test_existing_reservation_never_calls_native(tmp_path,monkeypatch):
    monkeypatch.setattr(mod,'OUTPUT',tmp_path/'draws');monkeypatch.setattr(mod,'RESERVATIONS',tmp_path/'reservations')
    mod.RESERVATIONS.mkdir();p=mod.RESERVATIONS/'one.json';p.write_text(json.dumps({'attempt_id':'one','optimization_addendum_sha256':BINDINGS['addendum']['sha256'],'status':'failed_attempt_retained'}))
    before=p.read_bytes();monkeypatch.setattr(mod.subprocess,'run',lambda *a,**k:pytest.fail('Must not retry'))
    result=mod.run_one('one',{'output_key':'one'},tmp_path/'activation',tmp_path,BINDINGS)
    assert not result['subprocess_called'] and not result['valid'] and p.read_bytes()==before


def test_failed_subprocess_preserved_and_next_draw_runs(tmp_path,monkeypatch):
    monkeypatch.setattr(mod,'OUTPUT',tmp_path/'draws');monkeypatch.setattr(mod,'RESERVATIONS',tmp_path/'reservations')
    calls=[]
    def fake(command,**kwargs):
        calls.append((command,kwargs['env']))
        return SimpleNamespace(returncode=1 if len(calls)==1 else 0)
    monkeypatch.setattr(mod.subprocess,'run',fake)
    first=mod.run_one('first',{'output_key':'first'},tmp_path/'activation',tmp_path,BINDINGS)
    second=mod.run_one('second',{'output_key':'second'},tmp_path/'activation',tmp_path,BINDINGS)
    assert first['status']=='native_wrapper_failed' and second['subprocess_called']
    assert not first['valid'] and not second['valid']  # Exit0 alone is insufficient.
    assert len(calls)==2 and all(x[1]['PYTHONPATH']==str(Path('snapshot/src').resolve()) for x in calls)
    assert all('--attempt-id' in x[0] and '--parent-activation' in x[0] for x in calls)


def test_later_chunks_require_separate_software_review():
    mod.require_chunk_release({},'m'*64,0,None,None)
    with pytest.raises(ValueError,match='pilot review'):
        mod.require_chunk_release({},'m'*64,1,None,None)
