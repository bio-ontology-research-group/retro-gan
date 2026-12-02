#!/usr/bin/env python3
"""Pinned sequence-only RF3 complex refolding with independent geometric assessment."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

CHECKPOINT='rf3_foundry_01_24_latest_remapped.ckpt'
REVISION='1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb'
NATIVE_PANEL_SHA='b1636a9b8a39410edd0e3b049c2096952321753f5985b29e62c52466d63a5fdd'
WEIGHT_SHA='364ef592fd8042a9cf4176d045015190f8322f961ccca38d891b20ca578d3bb0'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def write(path,value):
    path=Path(path);temp=path.with_name(path.name+'.writing')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def sequence_input(path,name):
    x=json.loads(path.read_text())
    if set(x)!={'version','sequences'} or x['version']!=1 or len(x['sequences'])!=2:raise ValueError('Only canonical binary sequence-only input accepted')
    first,second=x['sequences']
    if set(first)!={'protein'} or set(second)!={'rna'}:raise ValueError('Expected protein then RNA')
    protein,rna=first['protein'],second['rna']
    if protein!={'id':'A','sequence':protein.get('sequence'),'msa':'empty'} or rna!={'id':'B','sequence':rna.get('sequence')}:raise ValueError('Unexpected sequence constraints')
    if not protein['sequence'] or set(protein['sequence'])-set('ACDEFGHIKLMNPQRSTVWY'):raise ValueError('Noncanonical protein')
    if not rna['sequence'] or set(rna['sequence'])-set('ACGU'):raise ValueError('Noncanonical RNA')
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):raise ValueError('Unsafe case name')
    return {'name':name,'components':[{'seq':protein['sequence'],'chain_id':'A'},{'seq':rna['sequence'],'chain_id':'B','chain_type':'POLYRIBONUCLEOTIDE'}]}


def source_identity(source):
    revision=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    if revision!=REVISION:raise ValueError('Unexpected Foundry revision')
    if subprocess.check_output(['git','-C',str(source),'status','--porcelain','--untracked-files=no'],text=True).strip():raise ValueError('Tracked modifications to released Foundry source')
    files={str(p.relative_to(source)):sha(p) for base in ('models/rf3/src','models/rf3/configs') for p in sorted((source/base).rglob('*')) if p.is_file() and p.suffix in ('.py','.yaml')}
    if not files:raise ValueError('RF3 source missing')
    return {'revision':revision,'files':files,'wrapper_sha256':sha(__file__)}



def imported_identity(source):
    import rf3
    import rf3.inference_engines.rf3
    root=(source/'models/rf3/src').resolve()
    paths=[Path(rf3.__file__).resolve(),Path(rf3.inference_engines.rf3.__file__).resolve()]
    if any(not p.is_relative_to(root) for p in paths):raise ValueError('Imported RF3 lies outside pinned source tree')
    return {'module_paths':[str(p) for p in paths],'module_sha256':[sha(p) for p in paths]}


def observed_reference_binding(panel_path,case_id,input_path,observed_path):
    if panel_path is None or case_id is None:raise ValueError('Experimental accuracy requires the frozen native transfer panel and case')
    if sha(panel_path)!=NATIVE_PANEL_SHA:raise ValueError('Native transfer panel differs from frozen version')
    manifest=json.loads(panel_path.read_text());rows=[r for r in manifest['cases'] if r['case_id']==case_id]
    if len(rows)!=1:raise ValueError('Native case absent or duplicated')
    row=rows[0]
    if sha(input_path)!=row['files']['native_binary.yaml']['sha256']:raise ValueError('Input differs from the frozen full native sequences')
    if sha(observed_path)!=row['files']['observed_target_atoms.jsonl']['sha256']:raise ValueError('Observed target hash differs from native case')
    spec=sequence_input(input_path,case_id);deposited={c['canonical_chain']:c['deposited_sequence'] for c in row['chains']}
    if any(c['seq']!=deposited.get(c['chain_id']) for c in spec['components']):raise ValueError('Full native sequence mismatch')
    return {'panel_sha256':sha(panel_path),'case_id':case_id,'pdb_id':row['pdb_id'],'role':row['role'],'input_sha256':sha(input_path),'observed_atoms_sha256':sha(observed_path),'scope':row['target_scope'],'omitted_context':row['native_context']}


def audit_native_input(native,expected):
    from retro_gan.evaluation.joint_structure import AA,RNA
    arr=native.atom_array;chains={str(x) for x in arr.chain_id}
    if chains!={'A','B'}:raise ValueError('Native RF3 parser changed chain identities')
    result={}
    for component in expected['components']:
        chain=component['chain_id'];residues={}
        for c,n,res in zip(arr.chain_id,arr.res_id,arr.res_name):
            if c==chain:
                key=int(n)
                if key in residues and residues[key]!=str(res):raise ValueError('Inconsistent residue chemistry')
                residues[key]=str(res)
        if sorted(residues)!=list(range(1,len(component['seq'])+1)):raise ValueError('Native parser residue numbering changed')
        codes=AA if chain=='A' else RNA
        seq=''.join(codes.get(residues[i],'?') for i in sorted(residues))
        if seq!=component['seq']:raise ValueError('Native RF3 parser sequence mismatch')
        result[chain]={'sequence':seq,'sha256':hashlib.sha256(seq.encode()).hexdigest(),'residues':len(seq)}
    if native.template_selection or native.ground_truth_conformer_selection:raise ValueError('Unexpected structural conditioning')
    if any(info.get('msa_path') for info in native.chain_info.values()):raise ValueError('Unexpected MSA conditioning')
    return {'chains':result,'atom_count':len(arr),'templates':False,'ground_truth_conformers':False,'sequence_only':True}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['prepare','predict','assess'],required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--name',required=True);p.add_argument('--settings',type=Path,default=Path('configs/joint_codesign/rf3_evaluation_v1.json'));p.add_argument('--reference-observed-atoms',type=Path);p.add_argument('--native-panel',type=Path);p.add_argument('--native-case');p.add_argument('--reference-structure',type=Path);p.add_argument('--reference-protein-chain',default='A');p.add_argument('--reference-rna-chain',default='B');p.add_argument('--reference-protein-offset',type=int,default=0);p.add_argument('--reference-rna-offset',type=int,default=0);a=p.parse_args(argv)
    if a.reference_observed_atoms and a.reference_structure:p.error('Choose one reference type')
    if os.environ.get('LOCAL_MSA_DIRS'):raise ValueError('Clear LOCAL_MSA_DIRS; evaluator is single-sequence only')
    settings=json.loads(a.settings.read_text());spec=sequence_input(a.input,a.name);source=source_identity(a.source)
    if settings['foundry_revision']!=REVISION or settings['checkpoint_sha256']!=WEIGHT_SHA:raise ValueError('Unapproved evaluator identity')
    bundle_manifest=a.bundle/'manifest.json';bundle=json.loads(bundle_manifest.read_text());checkpoint=a.bundle/CHECKPOINT
    if bundle['sha256']!=WEIGHT_SHA or checkpoint.stat().st_size!=bundle['bytes']:raise ValueError('Checkpoint identity/size mismatch')
    receipt_path=a.output/'prepared.json';input_path=a.output/'input.json'
    identity={'input_sha256':sha(a.input),'settings_sha256':sha(a.settings),'source':source,'checkpoint_manifest_sha256':sha(bundle_manifest),'checkpoint_sha256':WEIGHT_SHA}
    if a.phase=='prepare':
        if a.output.exists():raise ValueError('Preparation output must be new')
        a.output.mkdir(parents=True)
        if sha(checkpoint)!=WEIGHT_SHA:raise ValueError('Checkpoint checksum mismatch')
        sys.path.insert(0,str(a.source/'models/rf3/src'))
        from rf3.utils.inference import InferenceInput
        native=InferenceInput.from_json_dict(spec);audit=audit_native_input(native,spec)
        write(input_path,spec)
        write(receipt_path,{'identity':identity,'native_input_sha256':sha(input_path),'native_parser_audit':audit,'checkpoint_stat':{'bytes':checkpoint.stat().st_size,'mtime_ns':checkpoint.stat().st_mtime_ns},'software':{n:importlib.metadata.version(n) for n in ['torch','atomworks','biotite']},'status':'CPU_input_gate_passed','checkpoint_loaded':False,'imported_source':imported_identity(a.source)})
        return
    prepared=json.loads(receipt_path.read_text())
    if prepared['identity']!=identity or prepared['native_input_sha256']!=sha(input_path):raise ValueError('Prepared identity changed')
    if json.loads(input_path.read_text())!=spec:raise ValueError('Native input changed')
    if {'bytes':checkpoint.stat().st_size,'mtime_ns':checkpoint.stat().st_mtime_ns}!=prepared['checkpoint_stat']:raise ValueError('CPU-verified checkpoint changed')
    execution=a.output/'execution.json'
    if a.phase=='predict':
        if execution.exists():raise ValueError('Attempt already exists; never silently retry')
        import torch
        from retro_gan.models.embeddings import normalize_gpu_uuid
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('One CUDA GPU required')
        sys.path.insert(0,str(a.source/'models/rf3/src'))
        from rf3.inference_engines.rf3 import RF3InferenceEngine
        from omegaconf import OmegaConf
        props=torch.cuda.get_device_properties(0);torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        report={'status':'running','identity':identity,'prepared_sha256':sha(receipt_path),'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'gpu':{'name':props.name,'uuid':normalize_gpu_uuid(props.uuid),'bytes':props.total_memory},'settings':settings,'reference_coordinates_provided_to_model':False,'imported_source':imported_identity(a.source)}
        write(execution,report);error=None
        try:
            kwargs={k:settings[k] for k in ('seed','diffusion_batch_size','n_recycles','num_steps','early_stopping_plddt_threshold','triangle_attention_backend','dense_attention_backend','template_noise_scale','fallback_conformer_to_input_coords')}
            engine=RF3InferenceEngine(ckpt_path=checkpoint,**kwargs)
            cfg=engine.initialize();(a.output/'resolved_engine.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
            engine.run(inputs=input_path,out_dir=a.output/'predictions',annotate_b_factor_with_plddt=True,skip_existing=False,template_selection=None,ground_truth_conformer_selection=None)
            target=a.output/'predictions'/a.name/f'{a.name}_model.cif'
            if not target.is_file():raise ValueError('RF3 returned without its only predicted structure')
            report['artifact_hashes']={str(f.relative_to(a.output)):sha(f) for f in sorted((a.output/'predictions').rglob('*')) if f.is_file()};report['status']='completed'
        except Exception as exc:error=exc;report['status']='failed';report['error']=repr(exc)
        finally:
            report.update(elapsed_seconds=time.monotonic()-start,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved());write(execution,report)
        if error is not None:raise error
        return
    outcome=json.loads(execution.read_text())
    if outcome['status']!='completed':raise ValueError('Cannot assess unfinished/failed prediction as a structure')
    for relative,digest in outcome['artifact_hashes'].items():
        if sha(a.output/relative)!=digest:raise ValueError('Prediction artifact checksum mismatch')
    from retro_gan.evaluation.joint_structure import read_atoms,remap_chains,geometry_report,compare_complex
    target=a.output/'predictions'/a.name/f'{a.name}_model.cif';atoms,_=read_atoms(target);atoms=remap_chains(atoms)
    expected={c['chain_id']:c['seq'] for c in spec['components']};geometry=geometry_report(atoms,expected)
    result={'status':'assessed','identity':identity,'execution_sha256':sha(execution),'geometry':geometry,'interpretation':settings['interpretation']}
    reference=None
    if a.reference_observed_atoms:
        result['native_reference_binding']=observed_reference_binding(a.native_panel,a.native_case,a.input,a.reference_observed_atoms)
        reference={}
        for r in map(json.loads,a.reference_observed_atoms.read_text().splitlines()):
            key=(r['canonical_chain'],r['full_deposited_sequence_position'],r['atom_name']);reference[key]={'chain':key[0],'position':key[1],'atom':key[2],**r}
        result.update(reference_scope='experimentally_observed_atoms_only',reference_sha256=sha(a.reference_observed_atoms))
    elif a.reference_structure:
        reference,_=read_atoms(a.reference_structure);reference=remap_chains(reference,a.reference_protein_chain,a.reference_rna_chain,a.reference_protein_offset,a.reference_rna_offset)
        ref_geometry=geometry_report(reference,expected)
        if not all(c['exact_expected_sequence'] and c['contiguous_from_one'] for c in ref_geometry['chains'].values()):raise ValueError('Generated reference sequence differs from refolded input')
        result.update(reference_scope='generated_scaffold_self_consistency_not_experimental_accuracy',reference_sha256=sha(a.reference_structure),reference_mapping={'protein':a.reference_protein_chain,'rna':a.reference_rna_chain,'protein_offset':a.reference_protein_offset,'rna_offset':a.reference_rna_offset})
    if reference is not None:
        comparison=compare_complex(atoms,reference);exact=all(c['exact_expected_sequence'] and c['contiguous_from_one'] for c in geometry['chains'].values());comparison['exact_input_sequence_verified']=exact;comparison['primary_accuracy_eligible']=comparison['primary_accuracy_eligible'] and exact;result['reference_comparison']=comparison
    path=a.output/'assessment.json'
    if path.exists():raise ValueError('Assessment already exists')
    write(path,result)

if __name__=='__main__':main()
