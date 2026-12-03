#!/usr/bin/env python3
"""Finish the interrupted checkpoint-200 export and selected native reload without training."""
import argparse
import importlib.metadata
import json
import shutil
from pathlib import Path

from retro_gan.models import experimental_rfd4_training as study
from retro_gan.models import joint_rfd4_training as engine
from retro_gan.models.joint_diffusion import file_sha, fresh, write_json
from experimental_rfd4_selection import validate_final_history, verify_training_report

STATE_OUTPUT = Path('outputs/experimental-rfd4-fragments-v1-finalization-cpu-v4')
FINAL_OUTPUT = Path('outputs/experimental-rfd4-fragments-v1-finalized-v4/train')


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    return {'path': str(path), 'sha256': file_sha(path)}


def checked(plan, key):
    return study.checked(plan['refs'][key])



def bundle_identity(path):
    info = path.stat()
    return {'inode': info.st_ino, 'bytes': info.st_size, 'mtime_ns': info.st_mtime_ns}


def verify_source_manifest(manifest):
    for entry in manifest.read_text().splitlines():
        digest, relative = entry.split('  ', 1)
        study.checked({'path': str(manifest.parent / relative), 'sha256': digest})

def cpu_evidence(plan):
    import torch
    from safetensors.torch import load_file

    checkpoint = read(checked(plan, 'checkpoint_receipt'))
    result = read(checked(plan, 'interrupted_result'))
    parent = read(checked(plan, 'checkpoint_parent_review'))
    started = read(checked(plan, 'training_started'))
    expected = {
        'update': 200, 'checkpoint_receipt_sha256': plan['refs']['checkpoint_receipt']['sha256'],
        'checkpoint_state_sha256': plan['refs']['checkpoint_state']['sha256'],
    }
    if (checkpoint['update'] != expected['update'] or result['checkpoint_update'] != expected['update']
            or checkpoint['state_sha256'] != expected['checkpoint_state_sha256']
            or any(result[k] != expected[k] for k in ('checkpoint_receipt_sha256', 'checkpoint_state_sha256'))
            or result.get('final_adapter_selected') is not False
            or parent.get('status') != 'parent_verified_checkpoint_at_full_training_budget'
            or parent.get('source_job_id') != result['job_id']
            or parent.get('update') != expected['update']
            or parent.get('checkpoint_state_sha256') != expected['checkpoint_state_sha256']
            or parent.get('final_selection_available') is not False):
        raise ValueError('Parent-reviewed final optimizer checkpoint and interrupted finalization required')
    if (file_sha(Path(engine.__file__)) != study.ENGINE_SHA
            or checkpoint['implementation_sha256'] != study.ENGINE_SHA
            or started['implementation_sha256'] != study.ENGINE_SHA
            or checkpoint['release'] != started['release']
            or started['protocol'] != engine.PROTOCOL
            or started['capped_resource_pilot'] is not False
            or started['max_updates_this_run'] != 200
            or checkpoint['prepared_manifest_sha256'] != plan['refs']['prepared_manifest']['sha256']):
        raise ValueError('Native engine, final protocol or preparation changed')
    state = torch.load(checked(plan, 'checkpoint_state'), map_location='cpu', weights_only=False)
    history = read(checked(plan, 'validation_history'))
    if ([entry['update'] for entry in history] != list(range(0, 201, 25))
            or state['history'] != history or state['update'] != 200
            or len(state['draws']) != 800 or set(state['rng']) != {'python', 'numpy', 'torch', 'cuda'}
            or not state['optimizer']['state']
            or {int(entry['step']) for entry in state['optimizer']['state'].values()} != {200}):
        raise ValueError('Incomplete optimizer checkpoint or validation history')
    best = min(history, key=lambda row: row['selection_loss'])
    if (best['update'] != state['best_step'] or best['selection_loss'] != state['best_loss']
            or not state['best_optimizer']['state']
            or {int(entry['step']) for entry in state['best_optimizer']['state'].values()} != {state['best_step']}):
        raise ValueError('Best optimizer and earliest validation minimum differ')
    exported = load_file(checked(plan, 'final_adapter_model'))
    current_hash = engine.tensor_hash(state['adapter'].items())
    best_hash = engine.tensor_hash(state['best_adapter'].items())
    if (best_hash != current_hash or engine.tensor_hash(exported.items()) != current_hash
            or current_hash == started['initial_adapter_sha256']):
        raise ValueError('This recovery requires the exact saved final PEFT export to equal the selected state')
    return started, state, history, best_hash


def export_cpu(plan, digest):
    import torch
    import rfproteina
    from peft import get_peft_model_state_dict
    from rfproteina.proteina import Proteina
    from rfproteina.utils.lora import load_lora_adapter

    started, state, _, best_hash = cpu_evidence(plan)
    source = Path(plan['native_source']).resolve()
    bundle = Path(plan['native_bundle']).resolve()
    release = engine.verify_release(source, bundle)
    if not Path(rfproteina.__file__).resolve().is_relative_to(source) or release != started['release']:
        raise ValueError('Finalization native release changed')
    torch.set_num_threads(8)
    model = Proteina.from_pretrained(bundle, local_files_only=True, device='cpu',
                                     nn_overrides={'attention_type': 'torch'})
    load_lora_adapter(model, checked(plan, 'final_adapter_model').parent)
    allowed = set(started['trainable_names'])
    named = list(model.named_parameters())
    if {name for name, _ in named if 'lora_' in name} != allowed:
        raise ValueError('Reconstructed adapter parameter names differ from training')
    reconstructed = engine.tensor_hash((name, param) for name, param in named if name not in allowed)
    if (reconstructed != started['initial_frozen_parameter_sha256']
            or engine.tensor_hash(get_peft_model_state_dict(model.nn).items()) != best_hash):
        raise ValueError('Reconstructed CPU frozen base/autoencoder or selected adapter differs')
    out = fresh(STATE_OUTPUT)
    adapter = out / 'selected_adapter'
    adapter.mkdir()
    shutil.copyfile(checked(plan, 'final_adapter_model'), adapter / 'adapter_model.safetensors')
    shutil.copyfile(checked(plan, 'final_adapter_config'), adapter / 'adapter_config.json')
    torch.save({'optimizer_at_selected_step': state['best_optimizer'], 'selected_update': state['best_step']},
               out / 'selected_optimizer.pt')
    shutil.copyfile(checked(plan, 'validation_history'), out / 'validation_history.json')
    write_json(out / 'training_evidence.json', dict(
        started, completed_updates=200, selected_update=state['best_step'], selected_validation_loss=state['best_loss'],
        final_adapter_sha256=best_hash, selected_adapter_state_sha256=best_hash,
        selected_adapter_is_unchanged_baseline=False, both_polymer_gradient_audit=state['gradient_audit'],
        training_case_draws=state['draws']))
    write_json(out / 'export.json', {
        'status': 'checkpoint200_cpu_export_complete_pending_native_reload', 'plan_sha256': digest,
        'checkpoint_receipt': plan['refs']['checkpoint_receipt'], 'checkpoint_state': plan['refs']['checkpoint_state'],
        'selected_update': state['best_step'], 'selected_validation_loss': state['best_loss'],
        'selected_adapter_state_sha256': best_hash, 'completed_optimizer_updates_in_export': 0,
        'reconstructed_frozen_base_sha256': reconstructed,
        'original_training_terminal_frozen_audit_verified': False,
        'bundle_files': {name: bundle_identity(bundle / name) for name in release['bundle_sha256']},
        'artifacts': [ref(out / name) for name in ['selected_adapter/adapter_model.safetensors',
                     'selected_adapter/adapter_config.json', 'selected_optimizer.pt', 'validation_history.json', 'training_evidence.json']],
    })


def gpu_finalize(plan, digest, export_ref, approval_ref):
    import torch
    import rfproteina
    from peft import get_peft_model_state_dict
    from rfproteina.proteina import Proteina
    from rfproteina.utils.lora import load_lora_adapter

    approval = read(study.checked(approval_ref))
    if approval != {
        'status': 'parent_approved_checkpoint200_native_reload_only', 'plan_sha256': digest,
        'cpu_export_sha256': export_ref['sha256'],
        'checkpoint_receipt_sha256': plan['refs']['checkpoint_receipt']['sha256'],
        'optimizer_updates_allowed': 0, 'generation_calls_allowed': 0,
    }:
        raise ValueError('Native reload requires separate parent approval')
    export_path = study.checked(export_ref)
    export = read(export_path)
    if (export_path != STATE_OUTPUT / 'export.json' or export['plan_sha256'] != digest
            or export['status'] != 'checkpoint200_cpu_export_complete_pending_native_reload'):
        raise ValueError('CPU export binding differs')
    for artifact in export['artifacts']:
        study.checked(artifact)
    started = read(STATE_OUTPUT / 'training_evidence.json')
    history = read(STATE_OUTPUT / 'validation_history.json')
    best_hash = export['selected_adapter_state_sha256']
    reconstructed = export['reconstructed_frozen_base_sha256']
    source = Path(plan['native_source']).resolve()
    bundle = Path(plan['native_bundle']).resolve()
    release = started['release']
    if (started['selected_adapter_state_sha256'] != best_hash
            or started['initial_frozen_parameter_sha256'] != reconstructed
            or export['original_training_terminal_frozen_audit_verified'] is not False
            or not Path(rfproteina.__file__).resolve().is_relative_to(source)
            or export['bundle_files'] != {name: bundle_identity(bundle / name) for name in release['bundle_sha256']}):
        raise ValueError('CPU-verified reconstruction or native release changed')
    software = {name: importlib.metadata.version(name) for name in ('torch', 'atomworks', 'peft')}
    if (any(started['software'][name] != version for name, version in software.items())
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).name != started['gpu_name']):
        raise ValueError('Native reload requires the same GPU model and software as training')
    prepared = checked(plan, 'prepared_manifest').parent
    training_prepared = read(prepared / 'manifest.json')
    validation = [case for case in training_prepared['cases'] if case['split'] == 'validation']
    checkpoint_best = next(row for row in history if row['update'] == started['selected_update'])
    torch.set_num_threads(8)
    torch.cuda.reset_peak_memory_stats()
    engine.seed_all(engine.PROTOCOL['seed'])
    model = Proteina.from_pretrained(bundle, local_files_only=True, device='cuda',
                                     nn_overrides={'attention_type': 'torch'})
    load_lora_adapter(model, STATE_OUTPUT / 'selected_adapter')
    model.eval()
    reloaded_hash = engine.tensor_hash(get_peft_model_state_dict(model.nn).items())
    if reloaded_hash != best_hash:
        raise ValueError('Strict PEFT reload changed adapter tensors')
    reload = engine.validate(model, prepared, validation, 'cuda')
    discrepancy = abs(reload['cases'][0]['native_optimized_loss'] - checkpoint_best['cases'][0]['native_optimized_loss'])
    if discrepancy > 1e-5:
        raise ValueError('Native validation reload differs')

    report = dict(started, status='completed',
                  selected_adapter_file_sha256=file_sha(STATE_OUTPUT / 'selected_adapter/adapter_model.safetensors'),
                  selected_adapter_config_sha256=file_sha(STATE_OUTPUT / 'selected_adapter/adapter_config.json'),
                  reload_validation_max_loss_difference=discrepancy,
                  validation_history_sha256=file_sha(STATE_OUTPUT / 'validation_history.json'),
                  completion_route='checkpoint200_recovered_native_reload',
                  original_training_process_terminal_frozen_audit_verified=False)
    validate_final_history(report, history, training_prepared)
    out = fresh(FINAL_OUTPUT)
    shutil.copytree(STATE_OUTPUT / 'selected_adapter', out / 'selected_adapter')
    for name in ('selected_optimizer.pt', 'validation_history.json'):
        shutil.copyfile(STATE_OUTPUT / name, out / name)
    write_json(out / 'reload_validation.json', reload)
    write_json(out / 'finalization.json', {
        'status': 'checkpoint200_native_reload_finalized', 'interrupted_job_id': 436253,
        'original_training_terminal_frozen_audit_verified': False,
        'reconstructed_frozen_base_sha256': reconstructed,
        'reconstructed_frozen_base_matches_initial_training_hash': True,
        'reconstructed_frozen_base_checked_on_CPU': True,
        'checkpoint': plan['refs']['checkpoint_receipt'], 'cpu_export': export_ref,
        'native_reload_parent_approval': approval_ref, 'native_reload_loss_difference': discrepancy,
        'new_optimizer_updates': 0, 'new_generation_calls': 0,
        'reload_gpu': started['gpu_name'], 'software': software,
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
    })
    report['finalization'] = ref(out / 'finalization.json')
    write_json(out / 'training.json', report)
    write_json(out / 'experimental_training.json', {
        'study_id': study.STUDY, 'status': 'completed', 'completed_updates': 200,
        'selected_update': started['selected_update'], 'parent_approval': plan['refs']['original_training_approval'],
        'shared_training_receipt': ref(out / 'training.json'), 'prepared_manifest': plan['refs']['prepared_manifest'],
        'completion_route': 'checkpoint200_recovered_native_reload', 'finalization': report['finalization'],
    })
    verify_training_report(out / 'training.json', prepared, release)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['check', 'export', 'reload'], required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--cpu-export-sha256')
    parser.add_argument('--reload-approval', type=Path)
    parser.add_argument('--reload-approval-sha256')
    args = parser.parse_args()
    plan = read(study.checked({'path': str(args.plan), 'sha256': args.plan_sha256}))
    for key, item in plan['refs'].items():
        if args.phase != 'reload' or key != 'checkpoint_state':
            study.checked(item)
    verify_source_manifest(checked(plan, 'source_manifest'))
    if checked(plan, 'finalizer').resolve() != Path(__file__).resolve():
        raise ValueError('Finalizer source differs')
    if args.phase != 'check' and plan['status'] != 'parent_approved_checkpoint200_cpu_export':
        raise ValueError('Checkpoint 200 recovery has not been activated')
    if args.phase == 'check':
        started, state, history, best = cpu_evidence(plan)
        print(json.dumps({'status': 'checkpoint200_export_inputs_verified', 'update': state['update'],
                          'selected_update': state['best_step'], 'selected_state_sha256': best}))
    elif args.phase == 'export':
        export_cpu(plan, args.plan_sha256)
    else:
        gpu_finalize(plan, args.plan_sha256, {'path': str(STATE_OUTPUT / 'export.json'), 'sha256': args.cpu_export_sha256},
                     {'path': str(args.reload_approval), 'sha256': args.reload_approval_sha256})


if __name__ == '__main__':
    main()
