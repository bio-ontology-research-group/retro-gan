import pytest

def test_multiple_known_partners_contribute_positive_mass():
    torch=pytest.importorskip('torch')
    from retro_gan.models.association_head import multi_positive_loss
    scores=torch.tensor([[2.,2.,-2.],[-2.,-2.,2.]],requires_grad=True)
    known=torch.tensor([[True,True,False],[False,False,True]])
    loss=multi_positive_loss(scores,known)
    assert loss.item()<.1
    loss.backward()
    assert torch.isfinite(scores.grad).all()
    with pytest.raises(ValueError,match='No unobserved'):multi_positive_loss(torch.ones(2,2),torch.ones(2,2,dtype=torch.bool))


def test_head_saved_weights_reproduce_scores_and_controls_share_split(tmp_path):
    torch=pytest.importorskip('torch')
    import json
    import numpy as np
    from types import SimpleNamespace
    from retro_gan.models.association_head import run,make_head
    from retro_gan.models.generator_data import file_sha
    from retro_gan.evaluation.splits import digest
    proteins=['ACDE','FGHI','KLMN','PQRS','TVWY','AFKP','DHMS']
    rnas=['AAAA','CCCC','GGGG','UUUU','ACAC','CGCG','UAUA']
    assignments=['train']*3+['validation']*2+['test']*2
    rows=[dict(pair_id=str(i),rt_sequence=p,rna_sequence=r,evidence_type='genomic_association',
        full_length_known=False,rt_cluster=f'p{i}',rna_cluster=f'r{i}',evaluation_group=f'g{i}',
        rna_family='f',rt_family_id='catalog1') for i,(p,r) in enumerate(zip(proteins,rnas))]
    pairs=tmp_path/'pairs.jsonl';pairs.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    splits=tmp_path/'splits.json';splits.write_text(json.dumps({'status':'frozen','pairs_sha256':file_sha(pairs),
        'assignments':{str(i):{'split':s,'evaluation_group':f'g{i}'} for i,s in enumerate(assignments)}}))
    rng=np.random.default_rng(1);x=rng.normal(size=(7,16)).astype(np.float32);y=rng.normal(size=(7,12)).astype(np.float32)
    embeddings=tmp_path/'features.npz';np.savez(embeddings,rt_sha256=[digest(p) for p in proteins],
        rna_sha256=[digest(r) for r in rnas],rt_embeddings=x,rna_embeddings=y)
    out=tmp_path/'run';args=SimpleNamespace(pairs=pairs,splits=splits,embeddings=embeddings,output=out,
        allow_inferred_regions=True,allow_exact_only_development=False,learning_rates=[.001],epochs=3,patience=2,threads=2,seed=17)
    report=run(args)
    assert 'composition_ridge' in report['test']
    assert report['split_sha256']==file_sha(splits)
    assert report['paired_comparisons']['family_lookup']['n_independent_groups']==2
    model=make_head(16,12);model.load_state_dict(torch.load(out/'head.pt',weights_only=True));model.eval()
    with np.load(out/'test_scores.npz',allow_pickle=False) as scores,np.load(out/'normalization.npz') as norms:
        px=np.stack([x[proteins.index(next(p for p in proteins if digest(p)==h))] for h in scores['rt_sha256']])
        ry=np.stack([y[rnas.index(next(r for r in rnas if digest(r)==h))] for h in scores['rna_sha256']])
        with torch.inference_mode():
            predicted=model(torch.from_numpy((px-norms['protein_center'])/norms['protein_scale']),
                            torch.from_numpy((ry-norms['rna_center'])/norms['rna_scale'])).numpy()
        np.testing.assert_allclose(predicted,scores['trained_projection_head'],rtol=1e-6)


def test_paired_comparison_preserves_ties_and_groups():
    import numpy as np
    from retro_gan.evaluation.comparison import compare_retrieval
    true=np.eye(2,dtype=bool)
    report=compare_retrieval(np.eye(2),np.zeros((2,2)),true,['same','same'])
    assert report['delta_mrr']==pytest.approx(.25)
    assert report['n_independent_groups']==1 and report['group_bootstrap_95pct'] is None
