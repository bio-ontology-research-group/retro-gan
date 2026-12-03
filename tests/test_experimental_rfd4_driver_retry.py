"""The one environment retry preserves frozen orchestration and requires native proof."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('driver_retry', Path(__file__).parents[1]/'scripts/hpc/run_experimental_rfd4_driver_retry.py')
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


def ref(path):
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def test_fresh_output_and_preoptimizer_failure_are_required(tmp_path):
    review = tmp_path/'review.json'
    review.write_text(json.dumps({'status': 'parent_verified_startup_failure', 'job_id': '434860', 'optimizer_updates': 0}))
    plan = {'output': str(module.RUN/'train'), 'refs': {
        'dispatcher': {'sha256': module.DISPATCHER_SHA},
        'retry_dispatcher': ref(Path(module.__file__)),
        'driver_preflight': ref(Path(__file__).parents[1]/'scripts/hpc/prepare_triton_cuda_driver.py'),
        'prior_failure_parent_review': ref(review)}}
    module.validate_retry(plan, 'validate')
    changed=copy.deepcopy(plan); changed['output']='outputs/experimental-rfd4-fragments-v1-train-pilot/train'
    with pytest.raises(ValueError, match='fresh'): module.validate_retry(changed,'validate')
    review.write_text(json.dumps({'status': 'parent_verified_startup_failure', 'job_id': '434860', 'optimizer_updates': 1}))
    changed=copy.deepcopy(plan); changed['refs']['prior_failure_parent_review']=ref(review)
    with pytest.raises(ValueError, match='pre-optimizer'): module.validate_retry(changed,'validate')
    with pytest.raises(ValueError, match='Changed'): module.validate_retry(plan,'validate')
