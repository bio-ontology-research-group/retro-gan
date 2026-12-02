import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from retro_gan.models.generator_data import (read_assigned_pairs, file_sha, shuffled_partners,
    family_representatives, decode_rna, RNA_ENCODING)
from retro_gan.models.generator import token_validity, paired_bootstrap


def record(index, split, protein=None, rna=None, family='f'):
    return dict(pair_id=f'p{index}', rt_sequence=protein or ['ACDEF','GHIKL','MNPQR'][index],
        rna_sequence=rna or ['ACGU','GGAA','UUCC'][index], rna_family=family,
        rt_cluster=f'rt{index}', rna_cluster=f'rna{index}', locus_cluster=f'locus{index}',
        evaluation_group=f'group{index}', evidence_type='genomic_association',
        full_length_known=False, rna_scope='cm_matched_region', split=split)


def write_fixture(tmp_path, rows):
    pairs=tmp_path/'pairs.jsonl'; splits=tmp_path/'splits.json'
    pairs.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    fields=('split','rt_cluster','rna_cluster','locus_cluster','evaluation_group')
    splits.write_text(json.dumps({'status':'frozen','pairs_sha256':file_sha(pairs),
        'assignments':{r['pair_id']:{k:r[k] for k in fields} for r in rows}}))
    return pairs,splits


def test_frozen_groups_preserved_and_metadata_checked(tmp_path):
    rows=[record(0,'train'),record(1,'validation'),record(2,'test')]
    p,s=write_fixture(tmp_path,rows)
    result=read_assigned_pairs(p,s,True)
    assert [r['evaluation_group'] for r in result]==['group0','group1','group2']
    root=json.loads(s.read_text());root['status']='proposal';s.write_text(json.dumps(root))
    with pytest.raises(ValueError,match='explicitly frozen'):read_assigned_pairs(p,s,True)
    root['status']='frozen';root['assignments']['p0']['rt_cluster']='wrong'
    s.write_text(json.dumps(root))
    with pytest.raises(ValueError,match='metadata mismatch'):read_assigned_pairs(p,s,True)


def test_dedup_preserves_sources_and_conflicting_families(tmp_path):
    rows=[record(0,'train'),record(1,'validation'),record(2,'test')]
    rows.append({**rows[0],'pair_id':'duplicate','rna_family':'other'})
    p,s=write_fixture(tmp_path,rows)
    result=read_assigned_pairs(p,s,True)
    train=next(r for r in result if r['split']=='train')
    assert len(result)==3 and train['model_weight']==1
    assert train['rna_family'] is None and train['rna_family_annotations']==['f','other']
    assert train['source_pair_ids']==['duplicate','p0']
    assert train['locus_cluster']==train['evaluation_group']


def test_split_hash_group_and_exact_partner_crossing_rejected(tmp_path):
    rows=[record(0,'train'),record(1,'validation'),record(2,'test')]
    rows[1]['evaluation_group']=rows[0]['evaluation_group']
    p,s=write_fixture(tmp_path,rows)
    with pytest.raises(ValueError,match='group crosses'):read_assigned_pairs(p,s,True)
    rows[1]['evaluation_group']='group1';rows[1]['rt_sequence']=rows[0]['rt_sequence']
    p,s=write_fixture(tmp_path,rows)
    with pytest.raises(ValueError,match='leakage'):read_assigned_pairs(p,s,True)
    p.write_text(p.read_text()+'\n')
    with pytest.raises(ValueError,match='checksum mismatch'):read_assigned_pairs(p,s,True)


def test_exact_only_requires_explicit_development_flag(tmp_path):
    rows=[record(0,'train'),record(1,'validation'),record(2,'test')]
    for r in rows:
        for k in ('rt_cluster','rna_cluster','evaluation_group'):r.pop(k)
    p=tmp_path/'pairs.jsonl';s=tmp_path/'splits.jsonl'
    p.write_text(''.join(json.dumps(r)+'\n' for r in rows));s.write_text(''.join(json.dumps({'pair_id':r['pair_id'],'split':r['split']})+'\n' for r in rows))
    with pytest.raises(ValueError,match='frozen split manifest'):read_assigned_pairs(p,s,True)
    result=read_assigned_pairs(p,s,True,True)
    assert all(r['evaluation_group'].startswith('exact_only:') for r in result)


def test_shuffle_never_chooses_observed_alternative_partner():
    rows=[record(0,'train'),record(1,'train'),record(2,'train')]
    rows.append({**rows[1],'pair_id':'alt','rna_sequence':rows[0]['rna_sequence']})
    shuffled=shuffled_partners(rows)
    assert shuffled['p0']==rows[2]['rt_sequence']
    assert shuffled['alt']==rows[2]['rt_sequence']
    rows[2]['split']='test'
    assert family_representatives(rows)['f'] in {rows[0]['rt_sequence'],rows[1]['rt_sequence']}


def test_invalid_special_tokens_not_hidden_by_decoder():
    assert token_validity([0,5,1,0])==dict(eos_terminated=True,unknown_token_before_eos=False,
        unexpected_pad_before_eos=False,unexpected_decoder_start=False)
    assert token_validity([0,2,5,1])['unknown_token_before_eos']
    assert token_validity([0,5,0,1])['unexpected_pad_before_eos']
    assert not token_validity([0,5])['eos_terminated']
    assert decode_rna('b j z u')=='ACGU'
    assert 'ACGU'.translate(RNA_ENCODING)=='bjzu'


def test_bootstrap_uses_frozen_groups_and_counts_unassessable():
    actual=[dict(pair_id=str(i),evaluation_group='same',nll_per_nt=1.) for i in range(10)]
    swaps=[{**r,'nll_per_nt':2.} for r in actual[:5]]
    report=paired_bootstrap(actual,swaps,replicates=10)
    assert report['n_assessable_pairs']==5 and report['n_independent_groups']==1
    assert report['group_bootstrap_95pct'] is None
    assert report['shuffled_minus_actual_nll_per_nt']==1.


def test_real_checkpoint_lora_cpu_update_and_reload(tmp_path):
    torch=pytest.importorskip('torch')
    pytest.importorskip('transformers');pytest.importorskip('peft')
    checkpoint=Path(__file__).resolve().parents[1]/'checkpoints/rnatranslator'
    if not (checkpoint/'provenance.json').exists():pytest.skip('Public checkpoint not staged')
    from retro_gan.models.generator import load_model,save_adapter,batch_tensors,score_rows,tokenizers
    torch.set_num_threads(2);torch.manual_seed(17)
    args=SimpleNamespace(checkpoint=checkpoint,device='cpu',batch_size=1)
    pt,rt=tokenizers(checkpoint)
    row=dict(pair_id='synthetic',evaluation_group='synthetic',rna_family=None,rna_sequence='ACGUACGU',
        input_ids=pt('ACDEFGHIK')['input_ids'],labels=rt('bjzubjzu')['input_ids'])
    model=load_model(args,train=True)
    params=[p for p in model.parameters() if p.requires_grad]
    assert 0<sum(p.numel() for p in params)<1_000_000
    optimizer=torch.optim.AdamW(params,lr=1e-4)
    model.train(); loss=model(**batch_tensors([row],'protein','cpu')).loss
    assert torch.isfinite(loss)
    loss.backward();optimizer.step()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    expected=score_rows(model,[row],'protein',args)[0]['nll']
    save_adapter(model,tmp_path/'adapter',{'test':'synthetic_one_update'})
    reloaded=load_model(args,tmp_path/'adapter')
    actual=score_rows(reloaded,[row],'protein',args)[0]['nll']
    assert actual==pytest.approx(expected,rel=1e-6)
    prepared=tmp_path/'prepared';prepared.mkdir();(prepared/'tokens.jsonl').write_text('')
    (prepared/'manifest.json').write_text(json.dumps({'tokens_sha256':file_sha(prepared/'tokens.jsonl'),
        'pairs_sha256':'other_pairs','split_sha256':'other_split',
        'checkpoint_provenance_sha256':file_sha(checkpoint/'provenance.json')}))
    args.prepared=prepared
    with pytest.raises(ValueError,match='different/unverified prepared dataset'):load_model(args,tmp_path/'adapter')
    del args.prepared
    weight=tmp_path/'adapter'/'adapter_model.safetensors'
    weight.write_bytes(weight.read_bytes()+b'bad')
    with pytest.raises(ValueError,match='integrity'):load_model(args,tmp_path/'adapter')


def test_generation_targets_keep_every_native_partner():
    from retro_gan.models.generator import generation_targets
    rows=[dict(pair_id='p1',rt_sha256='rt',rna_family='f',rna_sha256='rna1',rna_sequence='ACGU',source_pair_ids=['locus1']),
          dict(pair_id='p2',rt_sha256='rt',rna_family='f',rna_sha256='rna2',rna_sequence='GGAA',source_pair_ids=['locus2','locus3'])]
    targets=generation_targets(rows)
    assert len(targets)==1 and targets[0]['native_partner_count']==2
    assert targets[0]['source_pair_ids']==['locus1','locus2','locus3']
    assert {r['rna_sequence'] for r in targets[0]['known_native_RNAs']}=={'ACGU','GGAA'}


def test_cached_base_and_ram_best_snapshot_preserve_weights(tmp_path):
    torch=pytest.importorskip('torch');pytest.importorskip('transformers');pytest.importorskip('peft')
    import random
    from peft import get_peft_model_state_dict
    from retro_gan.models.generator import (load_model,seed_all,snapshot_best,serialize_best,
                                            score_rows,batch_tensors,tokenizers)
    checkpoint=Path(__file__).resolve().parents[1]/'checkpoints/rnatranslator'
    if not (checkpoint/'provenance.json').exists():pytest.skip('Public checkpoint not staged')
    torch.set_num_threads(2)
    args=SimpleNamespace(checkpoint=checkpoint,device='cpu',batch_size=1)
    seed_all(17);uncached=load_model(args,train=True)
    expected={k:v.detach().clone() for k,v in get_peft_model_state_dict(uncached).items()}
    del uncached
    for _ in range(2):
        seed_all(17);model=load_model(args,train=True,cache_base=True)
        for key,value in get_peft_model_state_dict(model).items():assert torch.equal(value,expected[key])
    pt,rt=tokenizers(checkpoint)
    row=dict(pair_id='synthetic',evaluation_group='one',rna_family=None,rna_sequence='ACGUACGU',
             input_ids=pt('ACDEFGHIK')['input_ids'],labels=rt('bjzubjzu')['input_ids'])
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
    model.train();model(**batch_tensors([row],'protein','cpu')).loss.backward();optimizer.step()
    best_nll=score_rows(model,[row],'protein',args)[0]['nll']
    snapshot=snapshot_best(model,optimizer,random.Random(17),{'selected_epoch':1},1,1)
    saved=[v.clone() for v in snapshot['adapter'].values()]
    # Deliberately change the later model; the earlier best state must survive.
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:p.add_(.25)
    for a,b in zip(saved,snapshot['adapter'].values()):assert torch.equal(a,b)
    trial=tmp_path/'trial';trial.mkdir();serialize_best(model,snapshot,trial)
    restored=load_model(args,trial/'best')
    assert score_rows(restored,[row],'protein',args)[0]['nll']==pytest.approx(best_nll,rel=1e-6)


def test_retrieval_reuses_identical_encoder_inputs(tmp_path,monkeypatch):
    import numpy as np
    import retro_gan.models.generator as generator
    calls=[]
    def fake_score(model,rows,condition,args):
        calls.append((len(rows),tuple(generator.inputs(rows[0],condition))))
        return [{'pair_id':r['pair_id'],'nll':float(int(r['pair_id'])+1),
                 'nll_per_nt':float(int(r['pair_id'])+1)/len(r['rna_sequence'])} for r in rows]
    monkeypatch.setattr(generator,'score_rows',fake_score)
    rows=[dict(pair_id=str(i),rt_sequence=p,rt_sha256=f'p{i}',rna_sequence=r,rna_sha256=f'r{i}',
        rna_family='f',evaluation_group=f'g{i}',input_ids=[7,1],labels=[i+3,1],family_input_ids=[7,1])
        for i,(p,r) in enumerate([('AAAA','ACGU'),('CCCC','GGAA')])]
    result=generator.likelihood_retrieval(None,rows,'protein',SimpleNamespace(output=tmp_path,seed=17))
    assert calls==[(2,(7,1))]
    assert result['unique_encoder_conditions_scored']==1 and result['reused_identical_condition_rows']==1
    with np.load(tmp_path/'recognition_scores.npz') as scores:
        np.testing.assert_array_equal(scores['raw_log_likelihood'][0],scores['raw_log_likelihood'][1])
        assert scores['observed'].sum()==2
