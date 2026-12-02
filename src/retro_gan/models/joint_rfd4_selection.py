"""Validation-only selection and strict provenance for the retron RFD4 adapter."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from .joint_diffusion import file_sha,write_json
from .joint_rfd4_training import PROTOCOL,FROZEN_PAIRS_SHA,FROZEN_SPLIT_SHA,QUALITY_POLICY_SHA,SOURCE_PANEL_SHA


def verify_training_report(path,prepared,release,*,adapter=None):
    report=json.loads(path.read_text());manifest=json.loads((prepared/'manifest.json').read_text())
    if report.get('status')!='completed' or report.get('capped_resource_pilot') is not False:
        raise ValueError('Only completed uncapped protocol trials enter selection')
    if report.get('protocol')!=PROTOCOL or report.get('release')!=release or manifest.get('release')!=release:
        raise ValueError('Training protocol/base release mismatch')
    if report.get('prepared_manifest_sha256')!=file_sha(prepared/'manifest.json'):
        raise ValueError('Adapter trained under another prepared dataset')
    required={'pairs_sha256':FROZEN_PAIRS_SHA,'split_manifest_sha256':FROZEN_SPLIT_SHA,
        'quality_policy_sha256':QUALITY_POLICY_SHA,'source_panel_sha256':SOURCE_PANEL_SHA}
    if any(manifest.get(k)!=v for k,v in required.items()):raise ValueError('Frozen training-data binding mismatch')
    adapter=Path(adapter) if adapter else path.parent/'selected_adapter'
    if file_sha(adapter/'adapter_model.safetensors')!=report['selected_adapter_file_sha256'] or file_sha(adapter/'adapter_config.json')!=report['selected_adapter_config_sha256']:
        raise ValueError('Selected adapter bytes/config differ from training report')
    history_path=path.parent/'validation_history.json'
    if file_sha(history_path)!=report.get('validation_history_sha256'):raise ValueError('Validation history hash mismatch')
    history=json.loads(history_path.read_text())
    selected=next((r for r in history if r['update']==report['selected_update']),None)
    if selected is None or selected['selection_loss']!=report['selected_validation_loss'] or selected['selection_loss']!=min(r['selection_loss'] for r in history):
        raise ValueError('Training selected checkpoint disagrees with validation history')
    expected_cases={r['case_id'] for r in manifest['cases'] if r['split']=='validation'}
    if not expected_cases:raise ValueError('No independent validation cases')
    for entry in history:
        if {r['case_id'] for r in entry['cases']}!=expected_cases or len(entry['cases'])!=len(expected_cases):
            raise ValueError('Validation case coverage mismatch')
        for row in entry['cases']:
            if [r['noise_time'] for r in row['noise_grid_results']]!=PROTOCOL['validation_time_grid']:
                raise ValueError('Every validation case must use the complete fixed noise grid')
    return report


def select(args):
    if args.output.exists():raise ValueError('Refusing existing selection receipt')
    prepared_manifest=json.loads((args.prepared/'manifest.json').read_text());release=prepared_manifest['release']
    reports=[(path,verify_training_report(path,args.prepared,release)) for path in args.training_receipts]
    if sorted(r['learning_rate'] for _,r in reports)!=PROTOCOL['learning_rates']:
        raise ValueError('Both predeclared learning-rate candidates, exactly once, are required')
    winner_path,winner=min(reports,key=lambda pair:(pair[1]['selected_validation_loss'],pair[1]['learning_rate']))
    selection={'status':'validation_only_selection','selection_rule':'Lowest fixed nine-time-grid native validation loss; lower LR breaks exact ties',
        'test_or_transfer_metrics_used':False,'release':release,'prepared_manifest_sha256':file_sha(args.prepared/'manifest.json'),
        'candidates':[{'training_receipt':str(path.resolve()),'training_receipt_sha256':file_sha(path),
            'learning_rate':r['learning_rate'],'selected_update':r['selected_update'],'selected_validation_loss':r['selected_validation_loss']} for path,r in reports],
        'selected_training_receipt':str(winner_path.resolve()),'selected_training_receipt_sha256':file_sha(winner_path),
        'selected_adapter':str((winner_path.parent/'selected_adapter').resolve()),
        'selected_adapter_file_sha256':winner['selected_adapter_file_sha256'],'selected_adapter_config_sha256':winner['selected_adapter_config_sha256'],
        'selected_adapter_is_unchanged_baseline':winner['selected_adapter_is_unchanged_baseline']}
    args.output.parent.mkdir(parents=True,exist_ok=True);write_json(args.output,selection)
    print(json.dumps(selection),flush=True)


def verify_selected_adapter(selection_path,training_prepared,release,*,training_receipt=None,adapter=None):
    selection=json.loads(selection_path.read_text())
    if selection.get('status')!='validation_only_selection' or selection.get('test_or_transfer_metrics_used') is not False or selection.get('release')!=release:
        raise ValueError('Validation-only adapter selection for this exact base release required')
    if selection['prepared_manifest_sha256']!=file_sha(training_prepared/'manifest.json'):
        raise ValueError('Selection/training preparation mismatch')
    report_path=Path(training_receipt or selection['selected_training_receipt'])
    if file_sha(report_path)!=selection['selected_training_receipt_sha256']:raise ValueError('Selected training receipt changed')
    adapter=Path(adapter or selection['selected_adapter']).resolve()
    report=verify_training_report(report_path,training_prepared,release,adapter=adapter)
    for filename,field in [('adapter_model.safetensors','selected_adapter_file_sha256'),('adapter_config.json','selected_adapter_config_sha256')]:
        if file_sha(adapter/filename)!=selection[field] or selection[field]!=report[field]:raise ValueError('Adapter bytes are not the selected trained model')
    return {'adapter_path':str(adapter),'selection_sha256':file_sha(selection_path),'training_receipt_sha256':file_sha(report_path),
        'training_prepared_manifest_sha256':file_sha(training_prepared/'manifest.json'),
        'adapter_file_sha256':report['selected_adapter_file_sha256'],'adapter_config_sha256':report['selected_adapter_config_sha256'],
        'adapter_state_sha256':report['selected_adapter_state_sha256'],
        'selected_update':report['selected_update'],'selected_learning_rate':report['learning_rate'],
        'selected_adapter_is_unchanged_baseline':report['selected_adapter_is_unchanged_baseline'],
        'scope':'Retron joint denoiser adaptation; selected by validation only; no functional binding claim'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--training-receipts',type=Path,nargs=2,required=True);p.add_argument('--output',type=Path,required=True)
    select(p.parse_args())

if __name__=='__main__':main()
