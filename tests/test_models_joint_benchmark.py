import json
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from retro_gan.models.joint_benchmark import build_plan,combine,empty_record,index,digest,generator_backend,audit_sequence_lengths
from retro_gan.models.joint_diffusion import file_sha

class JointBenchmarkDenominators(unittest.TestCase):
    def setUp(self):
        self.protocol=json.loads((Path(__file__).parents[1]/'configs/joint_codesign/matched_benchmark_v1.proposal.json').read_text())
    def test_all_attempts_and_real_monomer_controls(self):
        plan=build_plan(self.protocol)
        self.assertEqual(len(plan['attempts']),200)
        self.assertEqual(len(plan['monomer_attempts']),56)
        self.assertEqual(sum(r['mode']=='joint' for r in plan['attempts']),96)
        self.assertEqual(sum(r['independent_refolding_selected'] for r in plan['attempts']),104)
        monomers={r['design_id'] for r in plan['monomer_attempts']}
        for row in plan['attempts']:
            if row['mode']=='independent_pair':self.assertTrue(set(row['component_attempts']).issubset(monomers))
        self.assertEqual(plan,build_plan(self.protocol))
        for case in self.protocol['cases']:
            for polymer in ['protein','rna']:
                seeds={r['seed'] for r in plan['monomer_attempts'] if r['case_id']==case['case_id'] and r['polymer']==polymer}
                self.assertEqual(len(seeds),1)
        self.assertEqual(plan['raw_joint_diffusion_attempt_count'],96)
        self.assertEqual(plan['raw_monomer_attempt_count'],48)
        self.assertEqual(plan['joint_protein_redesign_count'],32)
        self.assertEqual(plan['protein_only_redesign_count'],8)

    def test_cascade_preserves_every_original_attempt_and_reuses_original_RNA(self):
        extended=build_plan(self.protocol)
        old=copy.deepcopy(self.protocol);old.pop('downstream_methods')
        previous=build_plan(old)
        current={r['design_id']:r for r in extended['attempts']+extended['monomer_attempts']}
        for row in previous['attempts']+previous['monomer_attempts']:
            self.assertEqual(current[row['design_id']],row)
        for row in current.values():
            if row['generator']!='rfd3na_ligandmpnn':continue
            if 'parent_attempt_id' in row:
                self.assertEqual(current[row['parent_attempt_id']]['generator'],'rfd3na_unchanged')
                self.assertEqual(row['redesign_seed'],17)
            if row['mode']=='independent_pair':
                protein,rna=[current[i] for i in row['component_attempts']]
                self.assertEqual(protein['mode'],'protein_only_redesign')
                self.assertEqual(rna['mode'],'rna_only')
                self.assertEqual(rna['generator'],'rfd3na_unchanged')
            self.assertEqual(row['newly_generated_polymers'],['protein'])
        with self.assertRaisesRegex(ValueError,'Downstream'):generator_backend('rfd3na_ligandmpnn')

    def test_downstream_plan_cannot_drift_from_executed_settings_or_pins(self):
        for key,value in [('temperature',.2),('seed',41),('checkpoint_sha256','unreviewed'),
                          ('joint_atom_context',0),('side_chain_context',1),('joint_protein_redesigns',31),
                          ('new_RNA_generation',True),('selection_or_retries',True)]:
            changed=copy.deepcopy(self.protocol);changed['downstream_stage'][key]=value
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'reviewed execution policy'):
                build_plan(changed)

    def test_missing_redesigned_protein_does_not_erase_reused_independent_RNA(self):
        planned=next(r for r in build_plan(self.protocol)['attempts'] if r['condition']=='rfd3na_ligandmpnn_independent')
        rna={'rna_sequence':'U'*planned['rna_length'],'rna_sha256':digest('U'*planned['rna_length']),'valid':True}
        result=audit_sequence_lengths(combine(planned,None,rna))
        self.assertFalse(result['valid']);self.assertIsNone(result['rt_sequence'])
        self.assertEqual(result['rna_sequence'],rna['rna_sequence'])
        self.assertTrue(result['rna_length_matches_expected'])
    def test_missing_components_remain_failed_and_metadata_cannot_change(self):
        plan=build_plan(self.protocol)
        row=next(r for r in plan['attempts'] if r['mode']=='partner_swap')
        result=combine(row,None,None)
        self.assertFalse(result['valid']);self.assertEqual(result['design_id'],row['design_id'])
        self.assertIsNone(result['structure_path'])
        self.protocol['cases'][1]['evaluation_group']=self.protocol['cases'][0]['evaluation_group']
        with self.assertRaises(ValueError):build_plan(self.protocol)

    def test_truncated_and_overlength_outputs_keep_full_index_denominator(self):
        scratch=Path(__file__).parents[1]/'outputs';scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root=Path(directory);pairs=[]
            for case in self.protocol['cases']:
                protein='A'*case['protein_length'];rna='U'*case['rna_length']
                case.update(rt_sha256=digest(protein),rna_sha256=digest(rna))
                pairs.append({'pair_id':case['source_pair_id'],'evaluation_group':case['evaluation_group'],
                    'rt_sequence':protein,'rna_sequence':rna,'rt_sha256':case['rt_sha256'],'rna_sha256':case['rna_sha256']})
            pairs_path=root/'pairs.jsonl';pairs_path.write_text(''.join(json.dumps(r)+'\n' for r in pairs))
            self.protocol['source_pairs_sha256']=file_sha(pairs_path)
            planned=build_plan(self.protocol)
            planned_path=root/'planned.json';planned_path.write_text(json.dumps(planned))
            joint=[r for r in planned['attempts'] if r['mode']=='joint'][:2]
            records=[]
            for row,delta in zip(joint,[-1,1]):
                record=empty_record(row,'native_length_validation_failed')
                protein='A'*(row['rt_length']+delta);rna='U'*row['rna_length']
                record.update(rt_sequence=protein,rt_sha256=digest(protein),rna_sequence=rna,rna_sha256=digest(rna),
                    planned_attempts_sha256=file_sha(planned_path))
                records.append(record)
            records_path=root/'records.jsonl';records_path.write_text(''.join(json.dumps(r)+'\n' for r in records))
            index(SimpleNamespace(planned=planned_path,pairs=pairs_path,records=[records_path],output=root/'index'))
            rows=[json.loads(line) for line in (root/'index/design_index.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),200)
            self.assertEqual({r['design_id'] for r in rows},{r['design_id'] for r in planned['attempts']})
            self.assertEqual(len((root/'index/monomer_index.jsonl').read_text().splitlines()),56)
            for expected,delta in zip(joint,[-1,1]):
                row=next(r for r in rows if r['design_id']==expected['design_id'])
                self.assertEqual(row['rt_length'],expected['rt_length'])
                self.assertEqual(row['rt_observed_length'],expected['rt_length']+delta)
                self.assertFalse(row['rt_length_matches_expected']);self.assertFalse(row['valid'])
                self.assertEqual(row['rt_sha256'],digest(row['rt_sequence']))
                self.assertIn('rt_length_mismatch',row['failure_reasons'])
            swapped=next(r for r in rows if r['mode']=='partner_swap' and r['component_attempts'][0]==joint[0]['design_id'])
            self.assertFalse(swapped['valid']);self.assertIn('rt_length_mismatch',swapped['failure_reasons'])

    def test_unknown_generator_and_hash_corruption_still_fail_closed(self):
        with self.assertRaisesRegex(ValueError,'Unknown generator'):generator_backend('unreviewed_model')
        self.protocol['models'][1]='unreviewed_model'
        with self.assertRaisesRegex(ValueError,'Unknown generator'):build_plan(self.protocol)
        row={'mode':'joint','rt_sequence':'A','rt_sha256':'wrong','rt_length':2,'valid':False,'failure_reasons':[]}
        with self.assertRaisesRegex(ValueError,'sequence/hash'):audit_sequence_lengths(row)

    def test_valid_monomer_does_not_require_absent_partner(self):
        row={'mode':'rna_only','rt_sequence':None,'rna_sequence':'GU','rna_sha256':digest('GU'),
             'rt_length':100,'rna_length':2,'valid':True,'failure_reasons':[]}
        audit_sequence_lengths(row)
        self.assertTrue(row['valid']);self.assertIsNone(row['rt_observed_length'])
        self.assertEqual(row['rna_observed_length'],2)
