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
