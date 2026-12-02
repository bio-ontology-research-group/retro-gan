#!/usr/bin/env python3
"""Official bundled 5vht RF3 installation control, separate from retron science."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import run_rf3_evaluator as helper

INPUT = 'models/rf3/tests/data/5vht_from_json.json'
MSA = 'models/rf3/tests/data/msas/5vht_A.a3m'
PINS = {
    INPUT: '91deba7e02b1d15c91cddee880463767c3517009fe00e62480608bcf429dfa12',
    MSA: 'a3e50dca83d8293c70b755365dd56a6a57dce6c27359480fcf00eb7104f82c82',
    'models/rf3/configs/inference_engine/rf3.yaml': 'd3692a0283b6bd388df82560e3cc3d7bff7470e99e9cbb5c2ae7dacb0ccc3311',
}
EXPECTED = {'n_recycles': 10, 'diffusion_batch_size': 5, 'num_steps': 50,
            'early_stopping_plddt_threshold': 0.5, 'triangle_attention_backend': 'auto',
            'dense_attention_backend': 'auto', 'fallback_conformer_to_input_coords': True,
            'template_selection': None, 'ground_truth_conformer_selection': None,
            'seed': 17, 'skip_existing': False}
NAME = '5vht_from_json'


def load(path):
    return json.loads(Path(path).read_text())


def rebase_input(original, source):
    if len(original) != 1 or original[0]['name'] != NAME:
        raise ValueError('Unexpected official input')
    result = copy.deepcopy(original)
    for component in result[0]['components']:
        if component['msa_path'] != MSA:
            raise ValueError('Unexpected official MSA path')
        component['msa_path'] = str((source / MSA).resolve())
    return result


def outcome(summary):
    value = summary.get('ptm')
    valid = isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)
    return {'ptm': value if valid else None, 'criterion': 'official top-ranked output pTM > 0.8',
            'passed': bool(valid and value > 0.8),
            'interpretation': 'Installation positive control only; not retron accuracy, binding, or a training label.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'predict'))
    parser.add_argument('--source', type=Path, default=Path('outputs/tools/foundry-1acc43ad'))
    parser.add_argument('--bundle', type=Path, default=Path('checkpoints/joint-codesign/rf3'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if os.environ.get('LOCAL_MSA_DIRS'):
        raise ValueError('Unexpected external MSA search paths')
    source = args.source.resolve()
    output = args.output.resolve()
    checkpoint = (args.bundle / helper.CHECKPOINT).resolve()
    source_identity = helper.source_identity(source)
    for path, digest in PINS.items():
        if helper.sha(source / path) != digest:
            raise ValueError('Pinned official input/config changed: ' + path)
    rebased = rebase_input(load(source / INPUT), source)
    identity = {'source': source_identity, 'checkpoint_sha256': helper.WEIGHT_SHA,
                'checkpoint_bytes': checkpoint.stat().st_size,
                'checkpoint_mtime_ns': checkpoint.stat().st_mtime_ns,
                'runner_sha256': helper.sha(__file__), 'official_file_hashes': PINS}
    overrides = [f'inputs={output / "input.json"}', f'out_dir={output / "predictions"}',
                 f'ckpt_path={checkpoint}', 'seed=17',
                 'raise_if_missing_msa_for_protein_of_length_n=10']
    # The extra MSA assertion checks input loading; sampling defaults stay unchanged.
    if args.phase == 'prepare':
        output.mkdir(parents=True, exist_ok=False)
        if helper.sha(checkpoint) != helper.WEIGHT_SHA:
            raise ValueError('Checkpoint checksum mismatch')
        (output / 'official_input.json').write_bytes((source / INPUT).read_bytes())
        helper.write(output / 'input.json', rebased)
        sys.path.insert(0, str(source / 'models/rf3/src'))
        from rf3.utils.inference import InferenceInput
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        native = InferenceInput.from_json_dict(rebased[0])
        chains = {str(x) for x in native.atom_array.chain_id}
        if chains != {'A', 'B'} or native.template_selection or native.ground_truth_conformer_selection:
            raise ValueError('Official native input changed chain/context semantics')
        msa_paths = {chain: native.chain_info[chain].get('msa_path') for chain in sorted(chains)}
        if any(Path(path).resolve() != (source / MSA).resolve() for path in msa_paths.values()):
            raise ValueError('Native parser did not preserve bundled MSA for both chains')
        residues = {(str(c), int(r)): str(n) for c, r, n in
                    zip(native.atom_array.chain_id, native.atom_array.res_id, native.atom_array.res_name)}
        if sum(res == 'PBF' for res in residues.values()) != 2:
            raise ValueError('Official noncanonical PBF chemistry was not preserved')
        with initialize_config_dir(config_dir=str(source / 'models/rf3/configs'), version_base='1.3'):
            cfg = compose(config_name='inference', overrides=overrides)
        effective = OmegaConf.to_container(cfg, resolve=True)
        for key, value in EXPECTED.items():
            if effective[key] != value:
                raise ValueError('Official CLI setting differs: ' + key)
        (output / 'resolved_cli_config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))
        helper.write(output / 'prepared.json', {
            'status': 'CPU_input_gate_passed', 'identity': identity,
            'input_sha256': helper.sha(output / 'input.json'),
            'config_sha256': helper.sha(output / 'resolved_cli_config.yaml'),
            'native_parser': {'msa_paths': {k: str(v) for k, v in msa_paths.items()},
                             'chain_residues': {c: sum(k[0] == c for k in residues) for c in chains},
                             'PBF_residues': 2, 'templates': False},
            'overrides': overrides, 'settings': EXPECTED,
            'changes_from_official_example': ['absolute local MSA path rebasing only; original chemistry retained',
                                              'seed17 replaces unspecified random seed',
                                              'fail if bundled MSA not loaded; no MSA generation or upload'],
            'outcome_rule': outcome({}), 'sample_policy': 'Official five samples and native ranking; retain all samples, no reruns.',
            'scope': 'Installation diagnostic only; excluded from retron science and adapter selection.'})
        return
    prepared = load(output / 'prepared.json')
    if (prepared['identity'] != identity or prepared['overrides'] != overrides
            or prepared['input_sha256'] != helper.sha(output / 'input.json')
            or load(output / 'input.json') != rebased
            or prepared['config_sha256'] != helper.sha(output / 'resolved_cli_config.yaml')):
        raise ValueError('CPU-verified preparation changed')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Exactly one allocated CUDA device required')
    if os.environ.get('FOUNDRY_DEVICE', 'auto') != 'auto':
        raise ValueError('Unexpected native accelerator override')
    command = [sys.executable, '-m', 'rf3.inference', *overrides]
    report = {'status': 'running', 'identity': identity, 'command': command,
              'prepared_sha256': helper.sha(output / 'prepared.json'),
              'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'settings': EXPECTED,
              'native_cli_defaults_preserved': True}
    execution = output / 'execution.json'
    with execution.open('x') as stream:
        json.dump(report, stream)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(source / 'models/rf3/src') + os.pathsep + env.get('PYTHONPATH', '')
    start = time.monotonic()
    error = None
    try:
        with (output / 'native.log').open('x') as log:
            result = subprocess.run(command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        report['returncode'] = result.returncode
        confidence = output / 'predictions' / NAME / f'{NAME}_summary_confidences.json'
        if result.returncode != 0:
            raise RuntimeError('Native CLI failed; see unchanged raw log')
        report['status'] = 'completed'
        report['outcome'] = outcome(load(confidence) if confidence.exists() else {})
        report['outcome']['structure_present'] = (confidence.parent / f'{NAME}_model.cif').is_file()
        report['outcome']['passed'] &= report['outcome']['structure_present']
        report['all_sample_confidences'] = {str(p.relative_to(output)): load(p)
            for p in sorted((output / 'predictions').rglob('*summary_confidences.json'))}
        report['saved_sample_count'] = sum('/seed-17_sample-' in path
                                          for path in report['all_sample_confidences'])
        report['outcome']['passed'] &= report['saved_sample_count'] == 5
    except Exception as exc:
        error = exc
        report.update(status='failed', error=repr(exc), outcome=outcome({}))
    finally:
        report['elapsed_seconds'] = time.monotonic() - start
        report['artifact_hashes'] = {str(p.relative_to(output)): helper.sha(p)
            for p in sorted((output / 'predictions').rglob('*')) if p.is_file()}
        helper.write(execution, report)
    if error:
        raise error


if __name__ == '__main__':
    main()
