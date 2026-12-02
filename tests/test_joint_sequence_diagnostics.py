from retro_gan.evaluation.joint_sequences import sequence_check,validate_index,diversity
from retro_gan.evaluation.generated_rna import digest
import pytest


def row(identifier='x',rt='ACDE',rna='ACGU'):
    return {'design_id':identifier,'condition':'unchanged','case_id':'a','family_is_condition':False,'rt_sequence':rt,'rna_sequence':rna,'rt_sha256':digest(rt),'rna_sha256':digest(rna),'rt_length':len(rt),'rna_length':len(rna),'searchable':{'protein':True,'rna':True}}


def test_missing_failed_attempt_cannot_disappear():
    with pytest.raises(ValueError,match='planned attempt'):validate_index([row()],['x','failed'])
    failed={**row('failed'),'rt_sequence':None,'rna_sequence':None,'valid':False}
    assert len(validate_index([row(),failed],['x','failed']))==2
    assert sequence_check(failed,'protein')==(False,'missing_sequence')


def test_sequence_hash_alphabet_and_family_contract():
    x=row();assert sequence_check(x,'rna')==(True,None)
    x['rna_sequence']='ACGT';assert sequence_check(x,'rna')[1]=='noncanonical_alphabet'
    x=row();x['rt_sha256']='bad';assert sequence_check(x,'protein')[1]=='sequence_hash_or_length_mismatch'
    x=row();x['family_is_condition']=True
    with pytest.raises(ValueError,match='family contract'):validate_index([x],['x'])


def test_diversity_keeps_duplicates_and_invalid_denominator():
    a=row();b=row('b');c=row('c',rt='ACDF',rna='ACGA');failed=row('failed');failed['searchable']={'protein':False,'rna':False}
    result=diversity([a,b,c,failed])
    assert result['attempts']==4 and result['valid_pairs']==3
    assert result['unique_pairs']==2 and result['maximum_pair_multiplicity']==2
    assert result['protein_mean_position_mismatch_fraction']==pytest.approx(1/6)


def test_truncation_cannot_redefine_planned_lengths():
    from retro_gan.evaluation.joint_sequences import planned_lengths
    shortened=row(rt='AC',rna='ACGU')
    result=planned_lengths(shortened,{'rt_length':4,'rna_length':4})
    assert result['rt']['status']=='truncated' and not result['rt']['matches_plan']
    with pytest.raises(ValueError,match='planned length'):planned_lengths(shortened,{})


def test_training_group_and_filter_receipt_binding():
    from retro_gan.evaluation.joint_sequences import training_case_integrity,QUALITY_POLICY_SHA
    case={'filter_pass':True,'split':'train','pair_id':'p','evaluation_group':'g','structure_sha256':'s'}
    native={'split':'train','evaluation_group':'g'};panel={**case,'input_sha256':'i'}
    receipt={'status':'assessed','quality_gate':{'joint_quality_pass':True},'input_structure_sha256':'s','policy_sha256':QUALITY_POLICY_SHA,'expected_input_sha256':'i','confidence_sha256':'a'*64}
    training_case_integrity(case,native,panel,receipt)
    with pytest.raises(ValueError,match='split/group'):training_case_integrity(case,{**native,'split':'validation'},panel,receipt)
    with pytest.raises(ValueError,match='split/group'):training_case_integrity(case,{**native,'evaluation_group':'other'},panel,receipt)
    with pytest.raises(ValueError,match='policy_sha256'):training_case_integrity(case,native,panel,{**receipt,'policy_sha256':'wrong'})


def test_profile_subset_keeps_unassessed_results_null_and_diversity():
    from retro_gan.evaluation.joint_sequences import validate_query_selection,mark_unrequested
    a=row('assessed');b=row('not_assessed')
    assert validate_query_selection([a,b],['assessed'])=={'assessed'}
    mark_unrequested(b)
    assert b['RT_status']==b['CM_status']=='not_requested_this_batch'
    assert b['CM_any_retron_strict'] is None and b['joint_retron_sequence_compatible'] is None
    assert b['training_local_matches']=={'protein':None,'rna':None}
    assert b['training_similarity_status']=='unavailable_qualified_reference'
    assert diversity([a,b])['valid_pairs']==2
    for bad in ([],['assessed','assessed'],['unknown']):
        with pytest.raises(ValueError,match='unique known'):validate_query_selection([a,b],bad)


def test_profile_only_rejects_fabricated_qualified_reference_before_io(tmp_path):
    from retro_gan.evaluation.joint_sequences import prepare
    with pytest.raises(ValueError,match='cannot claim a qualified'):
        prepare(None,None,None,None,tmp_path/'fake.json',None,None,None,tmp_path/'out',None,None,profiles_only=True)
    with pytest.raises(ValueError,match='Subset searches are only'):
        prepare(None,None,None,None,None,None,None,None,tmp_path/'out',None,None,query_design_ids=['x'])


def test_profile_summary_separates_unsearched_missing_and_negative(tmp_path):
    import json,hashlib
    from retro_gan.evaluation.joint_sequences import summarize
    rows=[row('searched'),row('unsearched'),row('missing')]
    for i,r in enumerate(rows):
        r.update(assessment_id=f'q{i}',profile_search_requested=i==0,sequence_issues={'protein':None,'rna':None},full_planned_lengths=True)
    rows[2].update(rt_sequence=None,rna_sequence=None,searchable={'protein':False,'rna':False},sequence_issues={'protein':'missing_sequence','rna':'missing_sequence'},full_planned_lengths=False)
    records=tmp_path/'records.jsonl';records.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    prepared={'files':{'records.jsonl':hashlib.sha256(records.read_bytes()).hexdigest()},'profiles_only':True,'profile_requested_attempts':1,'query_lengths':{'protein':{'q0':4},'rna':{'q0':4}},'target_lengths':{'protein':{},'rna':{}},'CM_lengths':{}}
    (tmp_path/'prepared.json').write_text(json.dumps(prepared))
    for name in ('cmsearch.tbl','protein_training.tsv','rna_training.tsv'):(tmp_path/name).write_text('')
    (tmp_path/'RT_scan').mkdir()
    for name in ('rt_hits.tsv','rt_domains.tsv'):(tmp_path/'RT_scan'/name).write_text('protein_id\n')
    summary=summarize(tmp_path);group=summary['groups']['unchanged']
    assert summary['all_attempts']==3
    assert group['profile_assessed_proteins']==1 and group['profile_not_requested_attempts']==2
    assert group['missing_protein_sequences']==1 and group['valid_proteins']==2
    assessed=[json.loads(x) for x in (tmp_path/'assessed_records.jsonl').read_text().splitlines()]
    assert assessed[0]['CM_any_retron_strict'] is False
    assert assessed[1]['CM_any_retron_strict'] is None and assessed[2]['CM_any_retron_strict'] is None
    assert summary['training_similarity_status']=='unavailable_qualified_reference'


def qualified_fixture():
    from retro_gan.models.joint_msa_provenance import CONDITION_ID
    cases=[{'case_id':s,'pair_id':s,'split':s,'evaluation_group':s,'filter_pass':True} for s in ('train','validation')]
    return {'identity':{'condition_id':CONDITION_ID,'derived_condition_manifest_sha256':'derived'},'cases':cases},[dict(r) for r in cases]


def test_derived_reference_requires_explicit_complete_global_condition(tmp_path):
    import json
    from retro_gan.evaluation.joint_sequences import reference_condition,prepare
    from retro_gan.models.joint_msa_provenance import CONDITION_ID
    q,pairs=qualified_fixture()
    assert reference_condition({'identity':{}},None,None,None,None,[]) is None
    with pytest.raises(ValueError,match='require explicit'):reference_condition(q,None,None,None,None,pairs)
    path=tmp_path/'derived.json'
    path.write_text(json.dumps({'schema_version':'retro_gan.derived_teacher.v1','condition_id':CONDITION_ID,'status':'assessment_complete','ready_for_qualification':False}))
    with pytest.raises(ValueError,match='assessment/provenance is incomplete'):
        reference_condition(q,path,None,None,None,pairs)
    with pytest.raises(ValueError,match='cannot claim a derived'):
        prepare(None,None,None,None,None,None,None,None,tmp_path/'out',None,None,profiles_only=True,derived_condition_manifest=path)


def test_derived_reference_keeps_all_passing_cases_and_rejects_partition_leakage(tmp_path,monkeypatch):
    import json,copy
    from retro_gan.evaluation.joint_sequences import reference_condition
    from retro_gan.models import joint_msa_provenance as msa
    q,pairs=qualified_fixture();context={'manifest_sha256':'derived','cases':{}}
    for case in q['cases']:
        path=tmp_path/(case['case_id']+'.json');path.write_text(json.dumps({'status':'assessed','quality_gate':{'joint_quality_pass':True}}))
        context['cases'][case['case_id']]={'prediction_status':'completed','refs':{'assessment':{'path':str(path),'sha256':msa.sha(path)}}}
    # The reviewed full49 loader is separately tested; exercise this adapter's
    # root binding, real all-pass inventory and frozen-partition validation.
    monkeypatch.setattr(msa,'load_condition',lambda *args:context)
    assert reference_condition(q,tmp_path/'manifest',None,None,None,pairs) is context
    wrong=copy.deepcopy(q);wrong['identity']['derived_condition_manifest_sha256']='tampered'
    with pytest.raises(ValueError,match='global derived'):reference_condition(wrong,tmp_path/'manifest',None,None,None,pairs)
    wrong=copy.deepcopy(q);wrong['cases'][1]['split']='train'
    with pytest.raises(ValueError,match='split/group'):reference_condition(wrong,tmp_path/'manifest',None,None,None,pairs)
    extra=tmp_path/'extra.json';extra.write_text(json.dumps({'status':'assessed','quality_gate':{'joint_quality_pass':True}}))
    context['cases']['omitted_pass']={'prediction_status':'completed','refs':{'assessment':{'path':str(extra),'sha256':msa.sha(extra)}}}
    with pytest.raises(ValueError,match='exactly all passing'):reference_condition(q,tmp_path/'manifest',None,None,None,pairs)


def test_reference_case_preserves_actual_calibration_input_not_panel_rebase(monkeypatch):
    from retro_gan.evaluation.joint_sequences import training_case_integrity,QUALITY_POLICY_SHA
    from retro_gan.models import joint_msa_provenance as msa
    case={'case_id':msa.CALIBRATION_CASE_ID,'filter_pass':True,'split':'train','pair_id':'p','evaluation_group':'g','structure_sha256':'s'}
    native={'split':'train','evaluation_group':'g'};panel={**case,'input_sha256':'original-noMSA'}
    receipt={'status':'assessed','quality_gate':{'joint_quality_pass':True},'input_structure_sha256':'s','policy_sha256':QUALITY_POLICY_SHA,'expected_input_sha256':'actual-calibration-input','confidence_sha256':'a'*64}
    provenance={'actual_input_sha256':'actual-calibration-input','panel_derived_input_sha256':'different-panel-YAML','execution_sha256':'original-draw'}
    monkeypatch.setattr(msa,'verify_qualified_case',lambda *args:provenance)
    assert training_case_integrity(case,native,panel,receipt,{'reviewed_context':True}) is provenance
    for changed in ('different-panel-YAML','original-noMSA'):
        with pytest.raises(ValueError,match='expected_input_sha256'):
            training_case_integrity(case,native,panel,{**receipt,'expected_input_sha256':changed},{'reviewed_context':True})
    with pytest.raises(ValueError,match='split/group'):
        training_case_integrity(case,{**native,'split':'validation'},panel,receipt,{'reviewed_context':True})
