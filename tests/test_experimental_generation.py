import copy
import importlib.util
import json
from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import prepare_experimental_generation as inventory
import run_experimental_generation as runner
from retro_gan.models.joint_benchmark import empty_record,digest

def plan():return inventory.build(json.loads((ROOT/'configs/joint_codesign/experimental_fragments_v1.json').read_text()),json.loads((ROOT/'data/structure_reference/experimental_fragments_v1_45refolds/manifest.json').read_text()))

def test_exact_frozen_denominators_and_no_extra_swap_sampling():
    p=plan();assert (len(p['native_calls']),len(p['paired_rows']),len(p['refolding_rows']),len(p['input_tasks']))==(70,80,45,16)
    assert sum(r['mode']=='joint' for r in p['native_calls'])==30
    assert sum(r['mode']=='partner_swap' for r in p['paired_rows'])==30
    assert all(r['mode'] in ['joint','protein_only','rna_only'] for r in p['native_calls'])
    assert sum(r['source_kind']=='observed_fragments' for r in p['refolding_rows'])==5

def test_nominal_duplicates_preserved_not_independent_biology():
    p=plan();assert len(p['nominal_duplicate_groups'])==6
    for group in p['nominal_duplicate_groups']:
        assert len(group['attempt_ids'])==2
        assert all(any(name in ident for ident in group['attempt_ids']) for name in ['Eco7_Ec78','ATPase_associated_IA'])
    assert len([r for r in p['native_calls'] if r.get('nominal_duplicate_group')])==12

def test_monomer_seed_uses_exact_model_and_case_domain():
    for row in plan()['native_calls']:
        if row['mode']=='joint':continue
        text=f"experimental_fragments_v1:{row['generator']}:{row['case_id']}:{row['paired_seed']}:{row['polymer']}"
        assert row['seed']==int(digest(text)[:8],16)

def test_failure_ledger_retains_all_rows_and_no_fabricated_pair_pose():
    p=plan();idx=inventory.index(p,{})
    assert len(idx['paired_rows'])==80 and len(idx['monomer_rows'])==40
    assert not any(r['valid'] for r in idx['paired_rows'])
    assert not any(r['structure_path'] for r in idx['paired_rows'])
    joint=next(r for r in p['native_calls'] if r['mode']=='joint' and r['seed']==17)
    failed=empty_record(joint,'native_failed');failed.update(rt_sequence='A'*joint['rt_length'],rt_sha256=digest('A'*joint['rt_length']))
    idx=inventory.index(p,{joint['attempt_id']:failed})
    swapped=next(r for r in idx['paired_rows'] if r['mode']=='partner_swap' and r['component_attempts'][0]==joint['attempt_id'])
    assert swapped['rt_sequence']==failed['rt_sequence'] and swapped['rna_sequence'] is None and not swapped['valid'] and swapped['structure_path'] is None
    changed=copy.deepcopy(failed);changed['seed']=99
    with pytest.raises(ValueError):inventory.index(p,{joint['attempt_id']:changed})

def test_input_tasks_match_actual_mode_and_hide_experimental_coordinates():
    p=plan()
    for task in p['input_tasks']:
        commands=inventory.prepare_commands(task,'PY','SOURCE','BUNDLE','CHECKPOINT','RECEIPT','OUT')
        assert all('experimental_fragments' not in ' '.join(c) for c in commands)
        if task['backend']=='rfd3na':assert task['mode']=='joint' and len(commands)==2
        else:assert len(commands)==1 and '--fixtures' in commands[0]
        for row in [r for r in p['native_calls'] if r['input_task_id']==task['task_id']]:assert runner.expected(row)==task['expected_polymers']

def test_activation_missing_never_reserves_or_samples(tmp_path):
    p=tmp_path/'plan.json';p.write_text('{}');row=plan()['native_calls'][0]
    with pytest.raises(ValueError,match='activation'):runner.validate_activation({'status':'pending'},p,row)

def test_native_rfd4_budget_and_final_adapter_only_override():
    baseline=runner.rfd4_overrides(Path('INPUT'),Path('BUNDLE'),Path('OUT'),17)
    adapted=runner.rfd4_overrides(Path('INPUT'),Path('BUNDLE'),Path('OUT'),17,'FINAL')
    assert adapted==baseline+['adapter_path=FINAL']
    assert 'generation.args.nsteps=60' in baseline and 'recycle_strategy=thinking_medium' in baseline
    assert 'num_replicates=1' in baseline and 'generation.args.inverse_folding=false' in baseline
    assert 'generation.args.partial_t_latent=null' in baseline

def test_native_CPU_receipts_reject_wrong_counts_masks_or_encoder_leakage(tmp_path):
    import prepare_experimental_generation_inputs as prep
    task=next(t for t in plan()['input_tasks'] if t['backend']=='rfd3na')
    receipt={'status':'passed','native_polymer_residues':task['expected_polymers'],'fixed_coordinate_atoms':0,'fixed_sequence_atoms':0,'fixture_atoms_retained':0}
    path=tmp_path/'receipt.json';path.write_text(json.dumps(receipt));prep.verify_receipt(task,path)
    for field in ['fixed_coordinate_atoms','fixed_sequence_atoms','fixture_atoms_retained']:
        changed=dict(receipt);changed[field]=1;path.write_text(json.dumps(changed))
        with pytest.raises(ValueError):prep.verify_receipt(task,path)
    task=next(t for t in plan()['input_tasks'] if t['backend']=='rfd4')
    receipt={'status':'passed','expected_polymers':task['expected_polymers'],'invariance_audit':{'encoder_invariance':{k:{'exactly_equal':True,'max_absolute_difference':0} for k in ['conditioning','sequence_representation','pair_representation']}}}
    path.write_text(json.dumps(receipt));prep.verify_receipt(task,path)
    receipt['invariance_audit']['encoder_invariance']['conditioning']['max_absolute_difference']=1
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError):prep.verify_receipt(task,path)
