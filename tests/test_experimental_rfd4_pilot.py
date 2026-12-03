"""A prospective pilot cannot run without actual native evidence and approval."""
import copy
import importlib.util
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('experimental_pilot', Path(__file__).parents[1]/'scripts/hpc/run_experimental_rfd4_pilot.py')
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


def plan():
    return {'status':'parent_approved_experimental_fragment_training',
            'study_id':'experimental_fragments_v1','gpu_pilot_authorized':True,
            'max_updates_this_run':25,'learning_rate':1e-5,'implementation_sha256':module.ADAPTER_SHA,
            'baseline_execution_sha256':module.BASELINE_SHA,'resume':None,'output':str(module.OUTPUT),
            'resources':{'GPU_family':'H100','minimum_GPU_bytes':80_000_000_000,'GPU_count':1,
                         'CPUs':8,'host_memory_GiB':64,'wall_minutes':30}}


def test_pending_proposal_cannot_execute(tmp_path):
    value=plan();value['status']='pending_actual_CPU_gate_and_parent_launch_review'
    p=tmp_path/'proposal.json';p.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='approved'):module.validate(p,module.sha(p))
    assert not (tmp_path/'attempt.json').exists()


def test_pilot_budget_resume_and_identity_are_fixed():
    module.validate_plan(plan())
    for key,value in [('gpu_pilot_authorized',False),('max_updates_this_run',200),
                      ('learning_rate',3e-5),('resume','checkpoint'),
                      ('implementation_sha256','0'*64),('output','primary-study')]:
        changed=plan();changed[key]=value
        with pytest.raises(ValueError):module.validate_plan(changed)
    changed=plan();changed['resources']['GPU_count']=2
    with pytest.raises(ValueError,match='resources'):module.validate_plan(changed)


def test_native_reference_is_mandatory_and_immutable(tmp_path):
    with pytest.raises(ValueError):module.checked(None)
    p=tmp_path/'actual.json';p.write_text('{}')
    ref={'path':str(p),'sha256':module.sha(p)};assert module.checked(ref)==p
    p.write_text('{"changed":true}')
    with pytest.raises(ValueError):module.checked(ref)


def test_H200_variant_keeps_scientific_budget_and_exact_memory_floor():
    value=plan();value['resources']=copy.deepcopy(module.RESOURCE_PRESETS['H200'])
    module.validate_plan(value)
    value['resources']['minimum_GPU_bytes']=80_000_000_000
    with pytest.raises(ValueError,match='resources'):module.validate_plan(value)
    value=plan();value['resources']['GPU_family']='A100'
    with pytest.raises(ValueError,match='resources'):module.validate_plan(value)


def test_command_is_first25_trial_without_restart_or_selection(tmp_path):
    prepared=tmp_path/'manifest.json';prepared.write_text('{}')
    argv=module.command(tmp_path/'approval.json','a'*64,prepared,tmp_path/'baseline.json')
    assert argv[argv.index('--max-updates')+1]=='25'
    assert argv[argv.index('--lr')+1]=='1e-5'
    assert '--resume' not in argv and '--prepared-sha256' in argv
    assert argv[argv.index('--parent-approval-sha256')+1]=='a'*64
