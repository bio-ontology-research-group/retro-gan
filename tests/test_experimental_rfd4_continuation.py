import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('continuation',Path(__file__).parents[1]/'scripts/hpc/run_experimental_rfd4_continuation.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_pending_continuation_and_missing_actual_state_fail_closed():
    with pytest.raises(ValueError,match='approved'):module.validate({'status':'pending_actual_pilot_review'})
    with pytest.raises(ValueError,match='unresolved'):module.checked(None)


def test_command_resumes_current_complete_state_with_total_budget_200():
    plan={'prepared_manifest_sha256':'a'*64,'refs':{'prepared_manifest':{'path':'prepared/manifest.json'},'baseline_execution':{'path':'baseline.json'},'runtime_entrypoint':{'path':'runtime.py'}}}
    argv=module.command(plan,Path('approval.json'),'b'*64,Path('checkpoint_000025/receipt.json'))
    assert argv[argv.index('--max-updates')+1]=='200'
    assert argv[argv.index('--resume')+1]=='checkpoint_000025/receipt.json'
    assert argv[argv.index('--lr')+1]=='1e-5'
    assert argv[argv.index('--output')+1]==str(module.RUN/'train')
    assert '--parent-approval-sha256' in argv
