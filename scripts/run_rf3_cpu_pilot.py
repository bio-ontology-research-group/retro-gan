#!/usr/bin/env python3
"""One native RF3 development prediction on CPU, preserving the frozen budget."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time

HELPER_SHA = 'cec52ac476e7b08fd4338cc8c087bce33602a526090432cc362c141b2d96ed54'
SETTINGS_SHA = '90d7d007ea22f30113774029e47639ed943ea2bc7aa8ff06592beab4fca6e32a'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('helper', 'source', 'bundle', 'prepared', 'input', 'settings', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    if hashlib.sha256(args.helper.read_bytes()).hexdigest() != HELPER_SHA:
        raise ValueError('Frozen evaluator helper changed')
    if hashlib.sha256(args.settings.read_bytes()).hexdigest() != SETTINGS_SHA:
        raise ValueError('Frozen scientific settings changed')
    loader = importlib.util.spec_from_file_location('frozen_rf3_evaluator', args.helper)
    helper = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(helper)
    if os.environ.get('FOUNDRY_DEVICE') != 'cpu' or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Explicit native CPU device and hidden GPUs required')
    if os.environ.get('LOCAL_MSA_DIRS'):
        raise ValueError('MSA directories are forbidden')
    settings = json.loads(args.settings.read_text())
    name = 'Ec83_development'
    spec = helper.sequence_input(args.input, name)
    if [len(c['seq']) for c in spec['components']] != [312, 38]:
        raise ValueError('This pilot must retain the existing full development case')
    native_binding = helper.observed_reference_binding(
        args.input.parent.parent / 'manifest.json', name, args.input,
        args.input.parent / 'observed_target_atoms.jsonl')
    source = helper.source_identity(args.source)
    bundle = json.loads((args.bundle / 'manifest.json').read_text())
    checkpoint = args.bundle / helper.CHECKPOINT
    if bundle['sha256'] != helper.WEIGHT_SHA or checkpoint.stat().st_size != bundle['bytes']:
        raise ValueError('Checkpoint manifest or size changed')
    identity = {'input_sha256': helper.sha(args.input), 'settings_sha256': helper.sha(args.settings),
                'source': source, 'checkpoint_manifest_sha256': helper.sha(args.bundle / 'manifest.json'),
                'checkpoint_sha256': helper.WEIGHT_SHA}
    prepared = json.loads((args.prepared / 'prepared.json').read_text())
    if prepared['identity'] != identity or prepared['status'] != 'CPU_input_gate_passed':
        raise ValueError('Prepared input identity changed')
    input_path = args.prepared / 'input.json'
    if helper.sha(input_path) != prepared['native_input_sha256'] or json.loads(input_path.read_text()) != spec:
        raise ValueError('Native prepared sequence input changed')
    if prepared['checkpoint_stat'] != {'bytes': checkpoint.stat().st_size, 'mtime_ns': checkpoint.stat().st_mtime_ns}:
        raise ValueError('CPU-verified checkpoint changed')
    if args.output.exists():
        raise ValueError('Preserve existing attempts; output directory must be new')
    args.output.mkdir(parents=True)
    for filename in ('prepared.json', 'input.json'):
        shutil.copy2(args.prepared / filename, args.output / filename)
    start = time.monotonic()
    report = {'status': 'running', 'identity': identity, 'prepared_sha256': helper.sha(args.prepared / 'prepared.json'),
              'cpu_entrypoint_sha256': helper.sha(__file__), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
              'scientific_settings': settings, 'frozen_GPU_plan_settings_sha256': SETTINGS_SHA,
              'declared_execution_differences': {'device': {'planned': 'CUDA', 'actual': 'CPU'},
                                                'precision': {'planned': 'bf16-mixed in pinned trainer source; GPU execution unobserved', 'actual': '32-true'}},
              'same_full_case_and_sampling_budget': True, 'core_model_modified': False,
              'native_case_binding': native_binding,
              'reference_coordinates_provided_to_model': False, 'cpu_threads': 16,
              'resource_cap': {'cpus': 16, 'memory_GiB': 64, 'wall_seconds': 5400},
              'interpretation': 'CPU FP32 development prediction; not a matched GPU benchmark result'}
    execution = args.output / 'execution.json'
    helper.write(execution, report)

    def terminated(signum, frame):
        raise TimeoutError('Scheduler termination signal ' + str(signum))

    signal.signal(signal.SIGTERM, terminated)
    error = None
    try:
        import torch
        from omegaconf import OmegaConf
        torch.set_num_threads(16)
        if torch.cuda.is_available():
            raise ValueError('CPU pilot unexpectedly sees CUDA')
        sys.path.insert(0, str(args.source / 'models/rf3/src'))
        from rf3.inference_engines.rf3 import RF3InferenceEngine
        report['imported_source'] = helper.imported_identity(args.source)
        kwargs = {k: settings[k] for k in ('seed', 'diffusion_batch_size', 'n_recycles', 'num_steps',
                  'early_stopping_plddt_threshold', 'triangle_attention_backend', 'dense_attention_backend',
                  'template_noise_scale', 'fallback_conformer_to_input_coords')}
        engine = RF3InferenceEngine(ckpt_path=checkpoint, **kwargs,
                                   trainer_overrides={'accelerator': 'cpu', 'precision': '32-true'})
        cfg = engine.initialize()
        (args.output / 'resolved_engine.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))
        if str(cfg.trainer.accelerator) != 'cpu' or str(cfg.trainer.precision) != '32-true':
            raise ValueError('Effective trainer device/precision differs from declared CPU settings')
        if int(cfg.model.net.inference_sampler.num_timesteps) != settings['num_steps']:
            raise ValueError('Effective sampler budget changed')
        for key in ('n_recycles', 'diffusion_batch_size'):
            if engine.transform_overrides[key] != settings[key]:
                raise ValueError('Effective transformation budget changed')
        if engine.early_stopping_plddt_threshold is not None:
            raise ValueError('Early stopping must remain disabled')
        model = engine.trainer.state['model']
        if engine.trainer.fabric.device.type != 'cpu':
            raise ValueError('Fabric did not select CPU')
        parameter_types = sorted({(p.device.type, str(p.dtype)) for p in model.parameters()})
        if parameter_types != [('cpu', 'torch.float32')]:
            raise ValueError('Model parameters are not exclusively CPU float32')
        report['effective_runtime'] = {'accelerator': str(cfg.trainer.accelerator),
             'precision': str(cfg.trainer.precision), 'parameter_device_dtypes': parameter_types,
             'fabric_precision_plugin': type(engine.trainer.fabric._precision).__name__,
             'steps': int(cfg.model.net.inference_sampler.num_timesteps),
             'recycles': engine.transform_overrides['n_recycles'],
             'samples': engine.transform_overrides['diffusion_batch_size'],
             'early_stopping': engine.early_stopping_plddt_threshold, 'torch': torch.__version__}
        handles = []

        def observe_forward(module, inputs):
            floating = [x for x in inputs if isinstance(x, torch.Tensor) and x.is_floating_point()]
            observation = {'cpu_autocast': torch.is_autocast_enabled('cpu'),
                           'cuda_autocast': torch.is_autocast_enabled('cuda'),
                           'input_device_dtypes': sorted({(x.device.type, str(x.dtype)) for x in floating})}
            if observation['cpu_autocast'] or observation['cuda_autocast']:
                raise ValueError('Unexpected autocast during actual native CPU forward')
            if any(x.device.type != 'cpu' or x.dtype != torch.float32 for x in floating):
                raise ValueError('Actual native forward input differs from CPU FP32')
            report['observed_native_forward'] = observation
            helper.write(execution, report)
            for handle in handles:
                handle.remove()

        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                handles.append(module.register_forward_pre_hook(observe_forward))
        helper.write(execution, report)
        engine.run(inputs=args.output / 'input.json', out_dir=args.output / 'predictions',
                   annotate_b_factor_with_plddt=True, skip_existing=False,
                   template_selection=None, ground_truth_conformer_selection=None)
        target = args.output / 'predictions' / name / (name + '_model.cif')
        if not target.is_file() or 'observed_native_forward' not in report:
            raise ValueError('Native prediction or actual precision observation missing')
        report['status'] = 'completed'
    except BaseException as exc:
        error = exc
        report['status'] = 'failed'
        report['error'] = repr(exc)
    finally:
        report['elapsed_seconds'] = time.monotonic() - start
        report['peak_resident_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        report['artifact_hashes'] = {str(f.relative_to(args.output)): helper.sha(f)
                                    for f in sorted((args.output / 'predictions').rglob('*')) if f.is_file()}
        helper.write(execution, report)
    if error is not None:
        raise error


if __name__ == '__main__':
    main()
