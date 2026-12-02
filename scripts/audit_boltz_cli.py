#!/usr/bin/env python3
"""Parse every emitted option with exact native Click, without model invocation."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path

UPSTREAM_MAIN_SHA = 'b5ded4dac1552af2e079c335d56e64ea580b4d5ca0202a9542385ce3e318c3b3'


def check_contract(upstream, command, expected):
    import click
    predict = upstream.cli.commands['predict']
    options = [x for x in command[1:] if x.startswith('--')]
    supported = {opt for parameter in predict.params for opt in parameter.opts}
    if len(options) != len(set(options)) or not set(options) <= supported:
        raise ValueError('Unknown or duplicate emitted native CLI option')
    # Constructing the context parses/types/checks all arguments; it does not invoke
    # the prediction callback, download artifacts, allocate a GPU or load a model.
    with predict.make_context('predict', command[1:]) as context:
        parsed = dict(context.params)
    for key, value in expected.items():
        if parsed.get(key) != value:
            raise ValueError('Native parsed value differs: ' + key)
    old = ['--preprocessing_threads' if x == '--preprocessing-threads' else x for x in command[1:]]
    try:
        predict.make_context('predict', old)
    except click.NoSuchOption as exc:
        if exc.option_name != '--preprocessing_threads':
            raise
    else:
        raise ValueError('Regression fixture did not reject the original unsupported option')
    return {'all_emitted_options': options, 'parsed_verified_values': {k: parsed[k] for k in expected},
            'old_option_rejected': True, 'prediction_callback_invoked': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('worker', 'input', 'settings', 'cache', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if importlib.metadata.version('boltz') != '2.2.1':
        raise ValueError('Wrong Boltz version')
    import boltz.main as upstream
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if sha(upstream.__file__) != UPSTREAM_MAIN_SHA:
        raise ValueError('Native CLI source differs from pinned Boltz audit')
    spec = importlib.util.spec_from_file_location('corrected_boltz_worker', args.worker)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.validate_input(args.input)
    settings = json.loads(args.settings.read_text())
    command = worker.prediction_command(args.input, args.cache, Path('unused-cli-contract-output'), settings)
    expected = {'data': str(args.input), 'cache': str(args.cache), 'out_dir': 'unused-cli-contract-output',
                'model': 'boltz2', 'accelerator': 'gpu', 'devices': 1, 'seed': 17,
                'recycling_steps': settings['recycling_steps'], 'sampling_steps': settings['sampling_steps'],
                'diffusion_samples': 1, 'max_parallel_samples': 1, 'step_scale': settings['step_scale'],
                'num_workers': settings['num_workers'], 'preprocessing_threads': 1,
                'output_format': 'mmcif', 'no_kernels': True, 'use_msa_server': False,
                'use_potentials': False, 'override': False}
    result = check_contract(upstream, command, expected)
    result.update(status='native_CLI_contract_passed', boltz_version='2.2.1',
                  upstream_main_sha256=sha(upstream.__file__), worker_sha256=sha(args.worker),
                  input_sha256=sha(args.input), settings_sha256=sha(args.settings),
                  command=command, audit_script_sha256=sha(__file__), model_loaded=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'options_checked': len(result['all_emitted_options'])}))


if __name__ == '__main__':
    main()
