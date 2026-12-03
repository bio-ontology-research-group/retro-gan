#!/usr/bin/env python3
"""One separately activated supplementary draw; frozen native model functions are reused."""
import argparse
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from prepare_experimental_generation import build, MODELS, PROTOCOL_SHA, MANIFEST_SHA
from experimental_rfd4_selection import verify_selected_adapter
from retro_gan.models.joint_diffusion import file_sha, fresh, write_json, extract_cif
from retro_gan.models.joint_benchmark import digest, empty_record, audit_sequence_lengths

NATIVE_RFD4_SHA='40e097c8df143aa5a5e5b62518dcd95baaef06563a1e162ecdb0d543cca67e51'
NATIVE_RFD3_SHA='bb607af9a8c16a0bcd7944090dbbec8208f5eaf98c52fca121abfcd83965106f'

def read(p):return json.loads(Path(p).read_text())
def checked(ref):
    p=Path(ref['path'])
    if not p.is_file() or p.is_symlink() or file_sha(p)!=ref['sha256']:raise ValueError('Changed bound artifact: '+str(p))
    return p

def validate_plan(plan):
    protocol=checked(plan['protocol']);manifest=checked(plan['manifest'])
    if file_sha(protocol)!=PROTOCOL_SHA or file_sha(manifest)!=MANIFEST_SHA:raise ValueError('Original supplementary plan required')
    expected=build(read(protocol),read(manifest))
    for field in ['native_calls','paired_rows','observed_controls','refolding_rows','input_tasks','nominal_duplicate_groups','counts']:
        if plan[field]!=expected[field]:raise ValueError('Frozen supplementary mapping changed: '+field)
    return plan

def validate_activation(activation,plan_path,row):
    if (activation.get('status')!='parent_approved_supplementary_generation'
            or activation.get('study_id')!='experimental_fragments_v1'
            or activation.get('generation_plan_sha256')!=file_sha(plan_path)
            or row['generator'] not in activation.get('approved_models',[])
            or row['attempt_id'] not in activation.get('approved_attempt_ids',[])):
        raise ValueError('Explicit supplementary model activation required')
    if activation.get('sampling')!={'RFD4_steps':60,'RFD4_network_passes':180,'RFD3NA_steps':200,'samples':1,'low_memory_mode':False}:
        raise ValueError('Scientific sampling budget changed')
    backend=activation['backends']['rfd3na' if row['generator']==MODELS[2] else 'rfd4']
    snapshot=Path(backend['source_snapshot']).resolve()
    for ref in backend['pinned_files']:checked(ref)
    for path in [Path(__file__).resolve(),Path(__file__).with_name('prepare_experimental_generation.py').resolve(),Path(__file__).with_name('experimental_rfd4_selection.py').resolve()]:
        if not path.is_relative_to(snapshot) or not any(Path(r['path']).resolve()==path and r['sha256']==file_sha(path) for r in backend['pinned_files']):raise ValueError('Supplementary imported orchestration is not snapshot-bound')
    # Verify actual imports, not just similarly named files in a directory.
    from retro_gan.models import joint_diffusion,joint_rfd4_run
    for module in [joint_diffusion,joint_rfd4_run]:
        path=Path(inspect.getsourcefile(module)).resolve()
        if not path.is_relative_to(snapshot):raise ValueError('Actual native runner import is outside immutable snapshot')
        if not any(Path(r['path']).resolve()==path and r['sha256']==file_sha(path) for r in backend['pinned_files']):raise ValueError('Actual runner import lacks a pinned source hash')
    if file_sha(joint_rfd4_run.__file__)!=NATIVE_RFD4_SHA:raise ValueError('Reviewed native RFD4 function changed')
    if file_sha(joint_diffusion.__file__)!=NATIVE_RFD3_SHA:raise ValueError('Reviewed native RFD3 function changed')
    if os.environ.get('PYTHONPATH')!=str(snapshot/'src'):raise ValueError('Child native imports require absolute snapshot-only PYTHONPATH')
    if os.environ.get('PYTHONNOUSERSITE')!='1':raise ValueError('User package isolation required')
    if row['generator']==MODELS[2] and backend.get('runtime_variant')!='original_native_default_dense_no_optimization':
        raise ValueError('Supplementary RFD3 route must be explicitly approved; primary motif-wrapper IDs cannot be repurposed')
    if row['generator']==MODELS[1] and not activation.get('selection_binding'):raise ValueError('Final selected supplementary adapter is unavailable')
    return backend

def expected(row):
    both={'protein':row['rt_length'],'rna':row['rna_length']}
    return both if row['mode']=='joint' else {row['mode'].removesuffix('_only'):both[row['mode'].removesuffix('_only')]}

def rfd4_overrides(prepared,bundle,out,seed,adapter=None):
    values=['inference_experiment=quickstart',f'inputs={prepared.resolve()/"input.cif"}',f'out_dir={out.resolve()/"native"}',f'hf_ckpt_path={bundle.resolve()}','hf_ckpt_revision=null','inference_backend=native','precision=bf16-mixed','compile_lengths=null','nn.attention_type=torch','num_replicates=1','batch_size=1','num_workers=2',f'seed={seed}','recycle_strategy=thinking_medium','generation.args.nsteps=60','generation.args.guidance_w=1.0','generation.args.partial_t_backbone=null','generation.args.partial_t_latent=null','generation.args.partial_trajectory_fraction_steps=null','generation.args.inverse_folding=false','prevalidate_inputs=true','skip_existing=false','compress_outputs=false','metrics_tags=[]','delete_failing_pre_oracle=false']
    if adapter:values.append('adapter_path='+adapter)
    return values

def rfd4(row,backend,task,activation,out):
    import torch
    import rfproteina
    from retro_gan.models.joint_rfd4 import verify_release
    source=Path(backend['source']);bundle=Path(backend['bundle']);prepared=Path(task['prepared'])
    release=verify_release(source,bundle)
    if not Path(rfproteina.__file__).resolve().is_relative_to(source.resolve()):raise ValueError('Native source mismatch')
    receipt=read(checked(task['receipt']))
    if (receipt.get('status')!='passed' or receipt.get('release')!=release or receipt.get('expected_polymers')!=expected(row)
        or file_sha(prepared/'input.cif')!=receipt.get('input_sha256')):raise ValueError('Native prepared input identity mismatch')
    audits=receipt.get('invariance_audit',{}).get('encoder_invariance',{})
    if set(audits)!={'conditioning','sequence_representation','pair_representation'} or any(a.get('exactly_equal') is not True or a.get('max_absolute_difference')!=0 for a in audits.values()):raise ValueError('Native encoder invariance gate failed')
    binding=None
    if row['generator']==MODELS[1]:
        selection=checked(activation['selection_binding'])
        binding=verify_selected_adapter(selection,Path(activation['training_prepared']),release)
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():raise ValueError('One BF16-capable GPU required')
    if torch.cuda.get_device_properties(0).total_memory<backend['minimum_GPU_bytes']:raise ValueError('Approved RFD4 GPU capacity unavailable')
    out=fresh(out);overrides=rfd4_overrides(prepared,bundle,out,row['seed'],binding['adapter_path'] if binding else None)
    write_json(out/'native_overrides.json',overrides)
    command=[sys.executable,'-m','retro_gan.models.joint_rfd4_run','_native','--source',str(source.resolve()),'--overrides',str((out/'native_overrides.json').resolve()),'--runtime-output',str((out/'resolved_runtime.json').resolve())]
    execution={'study_id':'experimental_fragments_v1','task':'supplementary_experimental_fragment_generation','adapted':bool(binding),'adapter_binding':binding,'release':release,'prepared_receipt_sha256':file_sha(checked(task['receipt'])),'input_sha256':receipt['input_sha256'],'expected_polymers':expected(row),'mode':row['mode'],'seed':row['seed'],'samples':1,'implementation_sha256':file_sha(__file__),'native_implementation_sha256':NATIVE_RFD4_SHA,'command':command,'gpu':torch.cuda.get_device_properties(0).name,'software':{k:importlib.metadata.version(k) for k in ['torch','atomworks','peft']}}
    write_json(out/'execution.json',execution);start=time.monotonic()
    with (out/'native.log').open('w') as log:result=subprocess.run(command,cwd=source,stdout=log,stderr=subprocess.STDOUT)
    execution.update(exit_code=result.returncode,elapsed_seconds=time.monotonic()-start);write_json(out/'execution.json',execution)
    designs=[]
    for path in sorted((out/'native').rglob('*_generated.cif')):
        design={'file':str(path.relative_to(out)),'sha256':file_sha(path)}
        try:design.update(extract_cif(path,expected(row),monomer=row['mode']!='joint'))
        except Exception as exc:design.update(issues=['output_parse_error'],parse_error=repr(exc))
        designs.append(design)
    key='valid_two_polymer_design' if row['mode']=='joint' else 'valid_single_polymer_design'
    verified={'attempted_samples':1,'output_structures':len(designs),'designs':designs,'all_expected_outputs_valid':len(designs)==1 and all(d.get(key,False) for d in designs)}
    write_json(out/'design_verification.json',verified)
    if result.returncode:raise RuntimeError('Native RFD4 failed; original attempt retained')
    runtime=read(out/'resolved_runtime.json')
    if runtime.get('full_simulation_calls')!=1 or runtime.get('partial_simulation_calls')!=0:raise ValueError('Full-noise native call audit failed')
    if binding and (runtime.get('actual_loaded_adapter_state_sha256')!=binding['adapter_state_sha256'] or runtime.get('actual_loaded_adapter_file_sha256')!=binding['adapter_file_sha256']):raise ValueError('Native adapter tensors differ from selected adapter')
    if not verified['all_expected_outputs_valid']:raise ValueError('Native output malformed; no redraw')

def run(plan_path,activation_path,attempt_id):
    plan=validate_plan(read(plan_path));activation=read(activation_path)
    matches=[r for r in plan['native_calls'] if r['attempt_id']==attempt_id]
    if len(matches)!=1:raise ValueError('Only one predeclared native call may execute')
    row=matches[0];backend=validate_activation(activation,plan_path,row);task=activation['prepared_inputs'][row['input_task_id']]
    checked(task['receipt'])
    out=Path(activation['output_root'])/digest(attempt_id)[:20]
    out=fresh(out) # Atomic exclusive directory creation: a failure cannot be silently sampled again.
    record=empty_record(row,'native_attempt_not_completed');record['planned_attempts_sha256']=file_sha(plan_path)
    record['activation_sha256']=file_sha(activation_path);write_json(out/'attempt.json',record)
    try:
        if row['generator'] in MODELS[:2]:rfd4(row,backend,task,activation,out/'run')
        else:
            from retro_gan.models.joint_diffusion import run as native_run
            import torch
            if torch.cuda.device_count()!=1 or torch.cuda.get_device_properties(0).total_memory<backend['minimum_GPU_bytes']:raise ValueError('Approved RFD3 GPU capacity unavailable')
            if os.environ.get('RFD3_LOW_MEMORY_MODE') not in (None,'0'):raise ValueError('Official low-memory omission is not this baseline')
            os.environ['RFD3_LOW_MEMORY_MODE']='0'
            prepared=Path(task['prepared']);case=read(prepared/'case.json')
            if case['expected_polymers']!=expected(row):raise ValueError('RFD3 input lengths differ')
            native_run(SimpleNamespace(source=Path(backend['source']),checkpoint=Path(backend['checkpoint']),checkpoint_receipt=checked(backend['checkpoint_receipt']),prepared=prepared,preflight_receipt=checked(task['receipt']),output=out/'run',seed=row['seed'],samples=1,steps=200,mode='joint'))
            cfg=read(out/'run/resolved_runtime.json')['resolved_inference_config']
            if cfg.get('low_memory_mode') is not False or cfg['inference_sampler']['num_timesteps']!=200:raise ValueError('Actual RFD3 runtime differs from declared dense budget')
    except Exception as exc:record.update(error=repr(exc),failure_reasons=['native_execution_or_validation_failure'])
    execution=out/'run/execution.json';verification=out/'run/design_verification.json'
    if execution.exists():record.update(execution_receipt_path=str(execution.resolve()),execution_receipt_sha256=file_sha(execution))
    if verification.exists():
        verified=read(verification);designs=verified.get('designs',[])
        if len(designs)==1:
            design=designs[0]
            for chain in design.get('chains',[]):
                polymer=chain['polymer'];prefix='rt' if polymer=='protein' else 'rna'
                record[prefix+'_sequence']=chain['sequence'];record[prefix+'_sha256']=chain['sequence_sha256']
                record[polymer+'_chain']=chain['chain'];record[polymer+'_residue_offset']=chain['residue_offset']
            record.update(structure_path=str((out/'run'/design['file']).resolve()),structure_sha256=design['sha256'])
            if verified.get('all_expected_outputs_valid') and 'error' not in record:record.update(valid=True,failure_reasons=[])
    audit_sequence_lengths(record);write_json(out/'attempt.json',record)
    write_json(out/'artifact_hashes.json',{str(p.relative_to(out)):file_sha(p) for p in out.rglob('*') if p.is_file()})
    return record

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--activation',type=Path,required=True);p.add_argument('--attempt-id',required=True)
    a=p.parse_args();result=run(a.plan,a.activation,a.attempt_id);print(json.dumps({'attempt_id':a.attempt_id,'valid':result['valid']}))
if __name__=='__main__':main()
