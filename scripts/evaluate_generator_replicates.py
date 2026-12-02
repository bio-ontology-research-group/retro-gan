#!/usr/bin/env python3
"""Score the six fixed-LR replications once; no ranking or seed selection."""
import argparse
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace
import time

import torch
from retro_gan.models.generator import evaluate
from retro_gan.models.generator_data import file_sha, load_prepared, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'checkpoint', 'selections', 'gpu-replicates', 'cpu-replicates', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        raise ValueError('Positive thread and batch counts required')
    torch.set_num_threads(args.threads)
    _, manifest = load_prepared(args.prepared)
    trials = []
    for condition in ('protein', 'null', 'family'):
        selection_path = args.selections / (condition + '.json')
        selection = json.loads(selection_path.read_text())
        if selection['test_accessed'] is not False or selection['selection_metric'] != 'validation_nll_per_nt':
            raise ValueError('Validation-only selection receipt required')
        identity = selection['identity']
        if identity['prepared_manifest'] != manifest or identity['condition'] != condition or identity['seed'] != 17:
            raise ValueError('Selection does not match the frozen primary study')
        learning_rate = selection['selected']['learning_rate']
        for seed in (23, 41):
            label = f'{condition}-seed{seed}'
            root = args.cpu_replicates if condition == 'null' else args.gpu_replicates
            adapter = root / label / f'lr_{learning_rate:.0e}' / 'best'
            receipt = json.loads((adapter / 'receipt.json').read_text())
            if (receipt['prepared_manifest'] != manifest or receipt['seed'] != seed
                    or receipt['condition'] != condition or receipt['learning_rate'] != learning_rate):
                raise ValueError(f'Replication receipt disagrees with frozen protocol: {label}')
            training_path = root / label / 'training.json'
            training = json.loads(training_path.read_text())
            expected_budget = {'epochs': 30, 'patience': 3, 'batch_size': 64, 'accumulation_steps': 1,
                               'learning_rates': [learning_rate], 'max_steps': None}
            if (training['test_scored'] is not False or training['pilot_step_cap'] is not None
                    or training['prepared_manifest'] != manifest or training['seed'] != seed
                    or training['condition'] != condition
                    or any(training['arguments'].get(key) != value for key, value in expected_budget.items())):
                raise ValueError(f'Replication training budget differs from fixed protocol: {label}')
            training_runtime = {'device': training['device'], 'torch': training['torch'],
                                'training_report_sha256': file_sha(training_path)}
            output = args.output / 'likelihood' / label
            if output.exists():
                raise ValueError(f'Replication output already exists: {output}')
            trials.append((label, condition, seed, adapter, output, file_sha(selection_path), training_runtime))
    runtime = {
        'software': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'peft', 'tokenizers', 'safetensors')},
        'device': args.device,
        'precision': 'bfloat16_autocast' if args.device == 'cuda' else 'float32',
        'source_sha256': {name: file_sha(name) for name in ('scripts/evaluate_generator_replicates.py', 'src/retro_gan/models/generator.py')},
    }
    if args.device == 'cuda':
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise ValueError('Exactly one BF16-capable allocated GPU required')
        properties = torch.cuda.get_device_properties(0)
        runtime.update(gpu_name=properties.name, gpu_total_bytes=properties.total_memory)
        if properties.total_memory < 8_000_000_000:
            raise ValueError('Likelihood scoring requires at least 8GB device memory')
    print(json.dumps({'runtime': runtime, 'trials': [trial[0] for trial in trials]}), flush=True)
    for label, condition, seed, adapter, output, selection_sha, training_runtime in trials:
        started = time.monotonic()
        if args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        evaluate(SimpleNamespace(prepared=args.prepared, checkpoint=args.checkpoint, adapter=adapter,
            output=output, device=args.device, batch_size=args.batch_size, threads=args.threads,
            condition=condition, split='test', seed=17, ranking=False))
        execution = {
            'variant': label, 'phase': 'replication_likelihood', 'ranking': False,
            'adapter_training_seed': seed, 'evaluation_seed': 17,
            'adapter_receipt_sha256': file_sha(adapter / 'receipt.json'),
            'selection_sha256': selection_sha, 'prepared_manifest': manifest,
            'runtime': runtime, 'batch_size': args.batch_size,
            'metrics_sha256': file_sha(output / 'metrics.json'),
            'elapsed_seconds': time.monotonic() - started,
            'training_runtime': training_runtime,
            'training_backend_sensitivity': training_runtime['device'] == 'cpu',
        }
        if args.device == 'cuda':
            execution.update(peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
            torch.cuda.empty_cache()
        write_json(output / 'execution.json', execution)
        print(json.dumps({'completed': label, 'elapsed_seconds': execution['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
