import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from retro_gan.evaluation.joint_sequence_recovery import compare_sequence,evaluate
from retro_gan.models.joint_benchmark import build_plan,digest,empty_record
from retro_gan.models.joint_diffusion import file_sha


class DescriptiveRecovery(unittest.TestCase):
    def test_changes_and_length_failures_are_distinct(self):
        result=compare_sequence('ACGU','AGGU','rna')
        self.assertEqual(result['changed_positions'],1)
        self.assertEqual(result['matching_positions'],3)
        self.assertEqual(result['positional_identity_fraction'],.75)
        self.assertFalse(result['exact_sequence_match'])
        short=compare_sequence('ACG','ACGU','rna')
        self.assertEqual(short['status'],'length_mismatch')
        self.assertIsNone(short['positional_identity_fraction'])
        self.assertEqual(compare_sequence(None,'ACGU','rna')['status'],'missing_sequence')
        self.assertEqual(compare_sequence('ACGN','ACGU','rna')['status'],'noncanonical_sequence')

    def test_all_attempts_and_two_different_reference_roles(self):
        root=Path(__file__).parents[1];scratch=root/'outputs';scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            work=Path(directory)
            protocol=json.loads((root/'configs/joint_codesign/matched_benchmark_v1.proposal.json').read_text())
            pairs=[]
            for case in protocol['cases']:
                protein='A'*case['protein_length'];rna='U'*case['rna_length']
                case.update(rt_sha256=digest(protein),rna_sha256=digest(rna))
                pairs.append({'pair_id':case['source_pair_id'],'evaluation_group':case['evaluation_group'],
                    'rt_sequence':protein,'rna_sequence':rna})
            pairs_path=work/'pairs.jsonl';pairs_path.write_text(''.join(json.dumps(r)+'\n' for r in pairs))
            protocol['source_pairs_sha256']=file_sha(pairs_path)
            plan=build_plan(protocol);planned=work/'plan.json';planned.write_text(json.dumps(plan))
            records=[empty_record(r,'missing_output') for r in plan['attempts']]
            selected=[r for r in records if r['generator']=='rfd4_unchanged' and r['mode']=='joint'][:3]
            for i,(row,delta) in enumerate(zip(selected,[0,-1,0])):
                protein='C'*(row['rt_length']+delta);rna=('U' if i==2 else 'G')*row['rna_length']
                row.update(rt_sequence=protein,rt_sha256=digest(protein),rna_sequence=rna,rna_sha256=digest(rna),valid=delta==0)
            index_path=work/'index.jsonl';index_path.write_text(''.join(json.dumps(r)+'\n' for r in records))
            binding=work/'binding.json';binding.write_text(json.dumps({'design_index_sha256':file_sha(index_path),'planned_attempts_sha256':file_sha(planned)}))
            fixtures=work/'fixtures';fixtures.mkdir();(fixtures/'manifest.json').write_text('{}')
            def fixture(directory,case):return {'protein':'C'*case['protein_length'],'rna':'G'*case['rna_length']},[]
            with patch('retro_gan.evaluation.joint_sequence_recovery.fixture_sequences',fixture):
                evaluate(SimpleNamespace(index=index_path,index_manifest=binding,planned=planned,pairs=pairs_path,fixtures=fixtures,output=work/'result'))
            actual=[json.loads(s) for s in (work/'result/records.jsonl').read_text().splitlines()]
            self.assertEqual(len(actual),200)
            row=next(r for r in actual if r['design_id']==selected[0]['design_id'])
            protein=row['comparisons']['protein']
            self.assertEqual(protein['native_length_source']['positional_identity_fraction'],0.)
            self.assertEqual(protein['hidden_parsing_fixture']['positional_identity_fraction'],1.)
            shortened=next(r for r in actual if r['design_id']==selected[1]['design_id'])
            self.assertEqual(shortened['comparisons']['protein']['hidden_parsing_fixture']['status'],'length_mismatch')
            rfd3=next(r for r in actual if r['generator']=='rfd3na_unchanged')
            self.assertEqual(rfd3['comparisons']['protein']['hidden_parsing_fixture']['status'],'not_applicable')
            report=json.loads((work/'result/report.json').read_text())
            paired=report['conditions']['rfd4_unchanged']['paired_comparisons']
            native=paired['native_length_source'];fixture=paired['hidden_parsing_fixture']
            self.assertEqual(native['all_planned_denominator'],32)
            self.assertEqual(native['both_assessable_denominator'],2)
            self.assertEqual(native['both_sequences_changed_count'],1)
            self.assertEqual(native['both_sequences_changed_fraction_of_all_planned'],1/32)
            self.assertEqual(native['both_sequences_changed_fraction_of_both_assessable'],.5)
            self.assertEqual(fixture['both_assessable_denominator'],2)
            self.assertEqual(fixture['both_sequences_changed_count'],0)
            self.assertEqual(fixture['both_sequences_changed_fraction_of_all_planned'],0.)
            inapplicable=report['conditions']['rfd3na_unchanged']['paired_comparisons']['hidden_parsing_fixture']
            self.assertEqual(inapplicable['status'],'not_applicable')
            self.assertEqual(inapplicable['all_planned_denominator'],32)
            self.assertEqual(inapplicable['both_assessable_denominator'],0)
            self.assertIsNone(inapplicable['both_sequences_changed_fraction_of_all_planned'])
            cascade=report['conditions']['rfd3na_ligandmpnn']
            self.assertIn('no new RNA sampling',cascade['sequence_origin']['rna'])
            self.assertEqual(cascade['paired_comparisons']['hidden_parsing_fixture']['status'],'not_applicable')
