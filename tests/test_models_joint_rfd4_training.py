import copy
import unittest
from retro_gan.models.joint_rfd4_training import validated_cases,validate_filter_receipt,PROTOCOL

class JointTrainingDataGate(unittest.TestCase):
    def setUp(self):
        self.pairs=[{'pair_id':'p1','split':'train','evaluation_group':'g1'},
                    {'pair_id':'p2','split':'validation','evaluation_group':'g2'}]
        self.manifest={'cases':[{'case_id':r['pair_id'],**r,'filter_pass':True} for r in self.pairs]}

    def test_qualified_independent_train_validation_required(self):
        self.assertEqual(len(validated_cases(self.manifest,self.pairs)),2)
        for change in ['empty_validation','unqualified','wrong_group','test','duplicate']:
            bad=copy.deepcopy(self.manifest)
            if change=='empty_validation':bad['cases']=bad['cases'][:1]
            if change=='unqualified':bad['cases'][0]['filter_pass']=False
            if change=='wrong_group':bad['cases'][1]['evaluation_group']='g1'
            if change=='test':bad['cases'][1]['split']='test'
            if change=='duplicate':bad['cases'].append(copy.deepcopy(bad['cases'][0]))
            with self.subTest(change=change),self.assertRaises(ValueError):validated_cases(bad,self.pairs)

    def test_group_cannot_cross_partitions_even_if_source_is_corrupt(self):
        pairs=copy.deepcopy(self.pairs);pairs[1]['evaluation_group']='g1'
        manifest=copy.deepcopy(self.manifest);manifest['cases'][1]['evaluation_group']='g1'
        with self.assertRaisesRegex(ValueError,'crosses'):validated_cases(manifest,pairs)


    def test_quality_boolean_cannot_replace_assessed_policy_and_input_binding(self):
        case={'structure_sha256':'s','pair_id':'p','evaluation_group':'g','split':'train'}
        panel={'pair_id':'p','evaluation_group':'g','split':'train','input_sha256':'i'}
        receipt={'status':'assessed','quality_gate':{'joint_quality_pass':True},'input_structure_sha256':'s','policy_sha256':'policy','expected_input_sha256':'i','confidence_sha256':'a'*64}
        validate_filter_receipt(case,receipt,panel,'policy')
        for field,value in [('status','failed'),('quality_gate',{'joint_quality_pass':False}),('input_structure_sha256','other'),('policy_sha256','changed'),('expected_input_sha256','other')]:
            altered=copy.deepcopy(receipt);altered[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):validate_filter_receipt(case,altered,panel,'policy')
