#!/usr/bin/env python3
"""Schedule six fixed cases through the unchanged Boltz worker, without retries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def claim(folder, identity):
    """Durably mark an attempt before process startup, including early failures."""
    execution = folder / 'execution.json'
    failed = folder / 'failed_process.json'
    if execution.exists() or failed.exists():
        return False
    # Existing panel/reporter recognizes this marker even if killed before the
    # worker can create execution.json. A later successful execution takes priority.
    with failed.open('x') as stream:
        json.dump({**identity, 'status': 'dispatch_started_without_completion',
                   'interpretation': 'Durable attempted-case marker; no scheduler liveness claim.'}, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--chunk-index', type=int, choices=range(8), required=True)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    for name, digest in plan['pinned_files'].items():
        if sha(name) != digest:
            raise ValueError('Frozen cohort, settings or worker changed: ' + name)
    manifest = json.loads(Path(plan['input_manifest']).read_text())
    expected = [r['case_id'] for r in manifest['cases'] if r['case_id'] != plan['preserved_pilot']]
    if len(expected) != 48 or [c for chunk in plan['chunks'] for c in chunk] != expected:
        raise ValueError('Chunk mapping must contain all48 remaining cases exactly once')
    source = {r['case_id']: r for r in manifest['cases']}
    root = Path(plan['output_root'])
    logroot = root / 'resource' / ('chunk-' + os.environ['SLURM_ARRAY_JOB_ID'] + '-' + str(a.chunk_index))
    logroot.mkdir(parents=True, exist_ok=True)
    outcomes = []
    for case_id in plan['chunks'][a.chunk_index]:
        folder = root / 'cases' / case_id
        input_path = root / 'inputs' / (case_id + '.yaml')
        if sha(input_path) != source[case_id]['input_sha256']:
            raise ValueError('Prepared input changed: ' + case_id)
        prepared = json.loads((folder / 'prepared.json').read_text())
        if prepared['input_sha256'] != sha(input_path) or prepared['settings_sha256'] != plan['settings_sha256']:
            raise ValueError('Prepared case identity differs: ' + case_id)
        identity = {'case_id': case_id, 'phase': 'predict', 'plan_sha256': sha(a.plan),
                    'slurm_job_id': os.environ['SLURM_JOB_ID'], 'chunk_index': a.chunk_index}
        if not claim(folder, identity):
            outcomes.append({**identity, 'status': 'preserved_existing_attempt'})
            continue
        command = [sys.executable, plan['worker'], '--phase', 'predict',
                   '--cache', 'checkpoints/boltz2', '--input', str(input_path),
                   '--output', str(folder), '--settings', plan['settings']]
        start = time.monotonic()
        result = {**identity, 'command': command}
        try:
            with (logroot / (case_id + '.log')).open('x') as stream:
                process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
            result.update(returncode=process.returncode, status='worker_exited')
            execution = folder / 'execution.json'
            if process.returncode != 0 or not execution.exists() or json.loads(execution.read_text()).get('status') != 'completed':
                result['status'] = 'failed'
            else:
                result['status'] = 'completed'
        except Exception as exc:
            result.update(status='failed', error=repr(exc))
        finally:
            result['elapsed_seconds'] = time.monotonic() - start
            # Atomic completion update preserves the durable marker on interruption.
            target = folder / 'failed_process.json'
            temporary = target.with_suffix('.json.dispatch-writing')
            temporary.write_text(json.dumps(result, indent=2) + '\n')
            temporary.replace(target)
        outcomes.append(result)
        (logroot / 'outcomes.json').write_text(json.dumps(outcomes, indent=2) + '\n')
    if any(r['status'] == 'failed' for r in outcomes):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
