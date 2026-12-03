#!/usr/bin/env python3
"""Read-only paired native-loss diagnostics on five exposed experimental groups.

Preparation cannot authorize inference. Evaluation requires the separately reviewed
final adapter binding; the original training manifest and its 3/1/1 split stay intact.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import importlib.util
import importlib.metadata
import os
import time
from pathlib import Path
from retro_gan.models import experimental_rfd4_training as study
from retro_gan.models import joint_rfd4_training as engine
from retro_gan.models.joint_diffusion import file_sha, fresh, write_json


def read(path):return json.loads(Path(path).read_text())
def ref(path,project_root=None):
    """Use project-relative references so identical bytes survive host relocation."""
    path=Path(path).resolve()
    root=Path(project_root).resolve() if project_root is not None else Path.cwd().resolve()
    name=str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    return {'path':name,'sha256':file_sha(path)}


def original_cases(path,digest):
    manifest=read(study.checked({'path':str(path),'sha256':digest}))
    inventory=read(study.checked(manifest['evidence_manifest']))
    protocol=read(study.checked(manifest['study_protocol']))
    study.validate_prepared(manifest,inventory,protocol)
    if file_sha(engine.__file__)!=study.ENGINE_SHA or manifest['implementation_sha256']!=file_sha(study.__file__):
        raise ValueError('Native preparation/validation implementation changed')
    rows=manifest['cases']+manifest['evaluation_cases']
    for row in rows:
        study.checked({'path':str(path.parent/row['cache']),'sha256':row['cache_sha256']})
        study.checked({'path':str(path.parent/row['case_id']/'input.cif'),'sha256':row['input_cif_sha256']})
        if read(path.parent/row['case_id']/'gate.json')!=row:
            raise ValueError('Actual per-case native gate differs')
    return manifest,sorted(rows,key=lambda r:r['case_id'])


def prepare(args):
    manifest,rows=original_cases(args.prepared,args.prepared_sha256)
    out=fresh(args.output)
    combined={'status':'read_only_five_case_evaluation_prepared_not_inference_authorization',
        'study_id':study.STUDY,'implementation':ref(__file__),
        'original_prepared_manifest':ref(args.prepared),
        'selection_validator':ref(args.selection_validator),
        'original_split_assignments':study.ASSIGNMENTS,'cases':rows,
        'native_validation_engine':ref(engine.__file__),
        'noise_time_grid':engine.PROTOCOL['validation_time_grid'],
        'unchanged_release':manifest['release'],
        'training_manifest_changed':False,'optimizer_allowed':False,
        'selection_allowed':False,'interim25_evaluation_allowed':False,
        'all_groups_previously_exposed':True,
        'interpretation':'Observed RT and processed-RNA fragment reconstruction loss. Eco8 is one held-out adaptation group, not an unseen foundation test or binding measurement.'}
    write_json(out/'manifest.json',combined)


def validate_combined(path,digest):
    combined=read(study.checked({'path':str(path),'sha256':digest}))
    original=study.checked(combined['original_prepared_manifest'])
    manifest,rows=original_cases(original,combined['original_prepared_manifest']['sha256'])
    if (combined.get('status')!='read_only_five_case_evaluation_prepared_not_inference_authorization'
            or combined.get('study_id')!=study.STUDY or combined.get('cases')!=rows
            or combined.get('original_split_assignments')!=study.ASSIGNMENTS
            or combined.get('noise_time_grid')!=engine.PROTOCOL['validation_time_grid']
            or combined.get('unchanged_release')!=manifest['release']
            or combined.get('training_manifest_changed') is not False
            or combined.get('optimizer_allowed') is not False
            or combined.get('selection_allowed') is not False
            or combined.get('interim25_evaluation_allowed') is not False
            or combined.get('all_groups_previously_exposed') is not True):
        raise ValueError('Combined evaluation scope or original split changed')
    if study.checked(combined['implementation']).resolve()!=Path(__file__).resolve():
        raise ValueError('Imported evaluator differs from prepared implementation')
    if study.checked(combined['native_validation_engine']).resolve()!=Path(engine.__file__).resolve():
        raise ValueError('Imported native validation engine differs')
    return combined,original,rows


def finite(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError('Nonfinite or malformed native loss')
    return value


def validate_scores(result,cases):
    expected={c['case_id']:c for c in cases};rows=result.get('cases',[])
    if len(rows)!=5 or len({r['case_id']for r in rows})!=5 or {r['case_id']for r in rows}!=set(expected):
        raise ValueError('Missing/duplicate native evaluation case')
    for row in rows:
        case=expected[row['case_id']]
        if row['evaluation_group']!=case['evaluation_group']:raise ValueError('Evaluation group mismatch')
        grid=row['noise_grid_results']
        if len(grid)!=9:raise ValueError('Incomplete fixed native noise grid')
        seed=int(hashlib.sha256(row['case_id'].encode()).hexdigest()[:8],16)
        for j,item in enumerate(grid):
            if item['noise_time']!=engine.PROTOCOL['validation_time_grid'][j] or item['noise_seed']!=(seed+j)%2**32:
                raise ValueError('Native noise grid/seed differs')
            finite(item['native_optimized_loss'])
            if set(item['polymer_modality_diagnostics'])!={'protein','rna'}:raise ValueError('Both polymer diagnostics required')
            for terms in [item['native_loss_terms'],*item['polymer_modality_diagnostics'].values()]:
                if not terms or any(finite(v) is None for v in terms.values()):raise ValueError('Missing native terms')
        if abs(finite(row['native_optimized_loss'])-sum(g['native_optimized_loss']for g in grid)/9)>1e-6:
            raise ValueError('Case loss does not equal fixed-grid mean')
        for polymer in ['protein','rna']:
            reported=row['polymer_modality_diagnostics'][polymer]
            if set(reported)!=set(grid[0]['polymer_modality_diagnostics'][polymer]):raise ValueError('Polymer loss term mismatch')
            for term,value in reported.items():
                if abs(finite(value)-sum(g['polymer_modality_diagnostics'][polymer][term]for g in grid)/9)>1e-6:
                    raise ValueError('Polymer loss does not equal fixed-grid mean')
    return {r['case_id']:r for r in rows}


def compare_scores(baseline,adapted,cases):
    left=validate_scores(baseline,cases);right=validate_scores(adapted,cases);rows=[]
    for case in cases:
        a=left[case['case_id']];b=right[case['case_id']]
        if a['optimized_terms']!=b['optimized_terms']:raise ValueError('Native optimized terms differ')
        polymers={}
        for polymer in ['protein','rna']:
            x=a['polymer_modality_diagnostics'][polymer];y=b['polymer_modality_diagnostics'][polymer]
            if set(x)!=set(y):raise ValueError('Model diagnostic terms differ')
            polymers[polymer]={k:{'pristine':x[k],'selected_adapter':y[k],'adapted_minus_pristine':y[k]-x[k]}for k in x}
        rows.append({'case_id':case['case_id'],'evaluation_group':case['evaluation_group'],
            'original_split':case['split'],'previously_exposed':True,
            'pristine_native_loss':a['native_optimized_loss'],'selected_adapter_native_loss':b['native_optimized_loss'],
            'adapted_minus_pristine':b['native_optimized_loss']-a['native_optimized_loss'],
            'polymer_modality_diagnostics':polymers,'noise_grid_points':9})
    groups={}
    for label in ['train','validation','evaluation','all_five_descriptive']:
        subset=[r for r in rows if label=='all_five_descriptive' or r['original_split']==label]
        groups[label]={'independent_system_groups':len(subset),
            'mean_adapted_minus_pristine':sum(r['adapted_minus_pristine']for r in subset)/len(subset),
            'polymer_diagnostic_mean_differences':{polymer:{term:sum(r['polymer_modality_diagnostics'][polymer][term]['adapted_minus_pristine']for r in subset)/len(subset)for term in subset[0]['polymer_modality_diagnostics'][polymer]}for polymer in ['protein','rna']}}
    return {'cases':rows,'macro_group_means':groups,
        'difference_sign':'negative means lower native reconstruction loss with selected adapter',
        'selection_or_hyperparameter_update_allowed':False,
        'interpretation':'Descriptive paired losses on five previously exposed groups; one held-out adaptation group, no population CI, no unseen-generalization or binding claim.'}



def load_selection_validator(binding):
    path=study.checked(binding)
    spec=importlib.util.spec_from_file_location('reviewed_experimental_selection',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    if Path(module.__file__).resolve()!=path.resolve():raise ValueError('Wrong selection validator import')
    return module.verify_selected_adapter


def run(args):
    combined,original,cases=validate_combined(args.manifest,args.manifest_sha256)
    # No Eco8 scoring, even pristine scoring, before final selection and review.
    selection=study.checked({'path':str(args.selection),'sha256':args.selection_sha256})
    approval=read(study.checked({'path':str(args.parent_approval),'sha256':args.parent_approval_sha256}))
    expected={'status':'parent_approved_final_experimental_native_loss_evaluation',
        'evaluation_manifest_sha256':args.manifest_sha256,'selection_sha256':args.selection_sha256,
        'implementation_sha256':file_sha(__file__),'no_selection_on_evaluation':True}
    if any(approval.get(k)!=v for k,v in expected.items()):raise ValueError('Final native-loss evaluation is not parent approved')
    release=engine.verify_release(args.source,args.bundle)
    if release!=combined['unchanged_release']:raise ValueError('Evaluation foundation release changed')
    verify_selected=load_selection_validator(combined['selection_validator'])
    binding=verify_selected(selection,original.parent,release)
    if binding['training_prepared_manifest_sha256']!=combined['original_prepared_manifest']['sha256']:
        raise ValueError('Selected adapter belongs to a different original preparation')
    import torch
    import rfproteina
    from rfproteina.proteina import Proteina
    from rfproteina.utils.lora import load_lora_adapter
    from peft import get_peft_model_state_dict
    if not Path(rfproteina.__file__).resolve().is_relative_to(args.source.resolve()):
        raise ValueError('Imported native predictor is outside pinned source')
    if torch.cuda.device_count()!=1:raise ValueError('Unchanged native validation requires one allocated CUDA GPU')
    software={name:importlib.metadata.version(name)for name in ['torch','atomworks','peft']}
    if any(binding['software'].get(k)!=v for k,v in software.items()):raise ValueError('Evaluation software differs from selected training')
    gpu_name=torch.cuda.get_device_properties(0).name
    if gpu_name!=binding['training_gpu_name']:
        raise ValueError('Paired native-loss evaluation requires the final training GPU model')
    if 'BF16' not in binding['training_precision'] or 'FP32' not in binding['training_precision']:
        raise ValueError('Final training precision is not the declared native BF16/FP32 setup')
    out=fresh(args.output);torch.set_num_threads(args.threads);started=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    execution={'status':'running','manifest':ref(args.manifest),'selection':ref(selection),
        'parent_approval':ref(args.parent_approval),'implementation':ref(__file__),
        'selection_validator':combined['selection_validator'],'adapter_binding':binding,
        'software':software,'gpu_name':gpu_name,
        'training_gpu_name':binding['training_gpu_name'],'same_GPU_model_as_training':True,
        'training_precision':binding['training_precision'],'precision_difference':False,
        'selected_update':binding['selected_update'],
        'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'native_validation_engine':ref(engine.__file__),
        'noise_time_grid':engine.PROTOCOL['validation_time_grid'],'precision':'native CUDA BF16 autocast; original FP32 parameters',
        'cases':5,'system_groups':5,'optimizer_called':False,'selection_updated':False}
    write_json(out/'execution.json',execution);results={}
    try:
        for condition in ['pristine','selected_adapter']:
            engine.seed_all(17)
            model=Proteina.from_pretrained(args.bundle,local_files_only=True,device='cuda',nn_overrides={'attention_type':'torch'})
            if condition=='selected_adapter':
                load_lora_adapter(model,Path(binding['adapter_path']))
                if engine.tensor_hash(get_peft_model_state_dict(model.nn).items())!=binding['adapter_state_sha256']:
                    raise ValueError('Strictly loaded selected adapter state differs')
            actual_dtypes=sorted({str(p.dtype)for p in model.parameters()})
            if actual_dtypes!=['torch.float32']:raise ValueError('Actual evaluation parameter precision differs')
            execution[condition+'_parameter_dtypes']=actual_dtypes
            for parameter in model.parameters():parameter.requires_grad_(False)
            model.eval();model.autoencoder.eval()
            results[condition]=engine.validate(model,original.parent,cases,'cuda')
            validate_scores(results[condition],cases)
            write_json(out/(condition+'.json'),results[condition])
            del model
            import gc
            gc.collect();torch.cuda.empty_cache()
        comparison=compare_scores(results['pristine'],results['selected_adapter'],cases)
        write_json(out/'comparison.json',comparison)
        execution.update(status='completed',artifact_hashes={name:file_sha(out/name)for name in ['pristine.json','selected_adapter.json','comparison.json']})
    except Exception as error:
        execution.update(status='failed_retained_no_retry',error=repr(error));raise
    finally:
        execution['elapsed_seconds']=time.monotonic()-started
        execution['peak_GPU_allocated_bytes']=torch.cuda.max_memory_allocated()
        execution['peak_GPU_reserved_bytes']=torch.cuda.max_memory_reserved()
        write_json(out/'execution.json',execution)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='phase',required=True)
    a=sub.add_parser('prepare');a.add_argument('--prepared',type=Path,required=True);a.add_argument('--prepared-sha256',required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--selection-validator',type=Path,required=True);a.set_defaults(func=prepare)
    a=sub.add_parser('run');a.set_defaults(func=run)
    for name in ['manifest','selection','source','bundle','parent-approval','output']:a.add_argument('--'+name,type=Path,required=True)
    for name in ['manifest-sha256','selection-sha256','parent-approval-sha256']:a.add_argument('--'+name,required=True)
    a.add_argument('--threads',type=int,default=8)
    args=p.parse_args();args.func(args)


if __name__=='__main__':main()
