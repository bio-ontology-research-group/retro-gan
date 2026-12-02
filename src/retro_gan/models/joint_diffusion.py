"""Pinned native joint diffusion integration; preserves every attempted design."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import re
import shutil
from pathlib import Path
import subprocess
import sys
import time

FOUNDRY_COMMIT = '1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb'
CHECKPOINT_URL = 'https://files.ipd.uw.edu/pub/rfdiffusion3na/rfd3na-1190.ckpt'
CHECKPOINT_BYTES = 2690139762
PARSER_FIXTURE_SHA = '4b5328104654b306f1e48e18f2305760d07f5d8ee9b798107df0760b259d5c95'
AA = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(), 'ARNDCQEGHILKMFPSTWYV'))
RNA = {x:x for x in 'ACGU'}


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')


def fresh(path):
    path = Path(path)
    if path.exists():
        raise ValueError(f'Refusing existing output: {path}')
    path.mkdir(parents=True)
    return path


def verify_source(path):
    path = Path(path).resolve()
    commit = subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
    if commit != FOUNDRY_COMMIT:
        raise ValueError('Foundry source differs from reviewed commit')
    if subprocess.check_output(['git','-C',str(path),'status','--porcelain','--untracked-files=no'],text=True).strip():
        raise ValueError('Foundry tracked source is modified')
    return {'repository':'https://github.com/RosettaCommons/foundry','commit':commit,
            'license_sha256':file_sha(path/'LICENSE.md')}


def verify_checkpoint(path, receipt_path):
    receipt=json.loads(Path(receipt_path).read_text())
    if receipt.get('source_url') != CHECKPOINT_URL or receipt.get('bytes') != CHECKPOINT_BYTES:
        raise ValueError('Checkpoint source/size receipt differs from reviewed release')
    if Path(path).stat().st_size != CHECKPOINT_BYTES or file_sha(path) != receipt.get('sha256'):
        raise ValueError('Checkpoint bytes do not match immutable staging receipt')
    return receipt


def validate_case(case):
    spec=case['specification']
    if spec.get('select_unfixed_sequence') is not True or spec.get('select_fixed_atoms') is not False:
        raise ValueError('Both entire polymer sequences and coordinates must be explicitly unfixed')
    polymers=set(case['expected_polymers'])
    if case['kind']=='synthetic_joint' and polymers!={'protein','rna'}:
        raise ValueError('Exactly protein and RNA are required for joint mode')
    if case['kind']=='synthetic_monomer' and polymers not in [{'protein'},{'rna'}]:
        raise ValueError('Explicit monomer mode requires exactly one polymer')
    if any(type(n) is not int or n<1 for n in case['expected_polymers'].values()):
        raise ValueError('Positive exact polymer lengths required')
    if case['kind'] in {'synthetic_joint','synthetic_monomer'}:
        n=case['expected_polymers']
        expected=f"{n['rna']}-{n['rna']}R" if 'rna' in n else ''
        if 'protein' in n:expected+=(',/0,' if expected else '')+f"{n['protein']}-{n['protein']}"
        allowed={'contig','length','input','select_unfixed_sequence','select_fixed_atoms'}
        if set(spec)!=allowed or spec.get('contig')!=expected or spec.get('input')!='parser_template.pdb' or case.get('parser_fixture_sha256')!=PARSER_FIXTURE_SHA:
            raise ValueError('Synthetic case requires the whitelisted unused parser fixture and de novo contigs')
        if spec['length']!=f"{sum(n.values())}-{sum(n.values())}":raise ValueError('Length constraint mismatch')
    else:
        raise ValueError('Only synthetic case approved in this initial wrapper; real scaffold requires audited atom preparation')


def prepare(args):
    if file_sha(args.parser_template)!=PARSER_FIXTURE_SHA:raise ValueError('Only the pinned official parser fixture is accepted')
    case={'parser_fixture_sha256':PARSER_FIXTURE_SHA,'kind':'synthetic_joint','scope':'Synthetic RNA/protein feasibility; not a retron or function claim',
          'expected_polymers':{'protein':args.protein_length,'rna':args.rna_length},
          'specification':{'input':'parser_template.pdb','contig':f'{args.rna_length}-{args.rna_length}R,/0,{args.protein_length}-{args.protein_length}',
                           'length':f'{args.rna_length+args.protein_length}-{args.rna_length+args.protein_length}',
                           'select_unfixed_sequence':True,'select_fixed_atoms':False}}
    mode=getattr(args,'mode','joint')
    if mode!='joint':
        polymer={'protein_only':'protein','rna_only':'rna'}[mode]
        length=case['expected_polymers'][polymer]
        case['kind']='synthetic_monomer';case['scope']='Independent native single-polymer unconditional control'
        case['expected_polymers']={polymer:length}
        case['specification']['contig']=f'{length}-{length}'+('R' if polymer=='rna' else '')
        case['specification']['length']=f'{length}-{length}'
    validate_case(case)
    out=fresh(args.output);shutil.copyfile(args.parser_template,out/'parser_template.pdb');write_json(out/'case.json',case)
    write_json(out/'input.json',{case['kind']:case['specification']})
    write_json(out/'manifest.json',{'case_sha256':file_sha(out/'case.json'),'input_sha256':file_sha(out/'input.json')})
    return case


def preflight(args):
    """CPU-only native input build verifies actual conditioning annotations."""
    case=json.loads((args.prepared/'case.json').read_text());validate_case(case)
    manifest=json.loads((args.prepared/'manifest.json').read_text())
    if file_sha(args.prepared/'case.json')!=manifest['case_sha256'] or file_sha(args.prepared/'input.json')!=manifest['input_sha256']:
        raise ValueError('Prepared input hash mismatch')
    source=verify_source(args.source);checkpoint=verify_checkpoint(args.checkpoint,args.checkpoint_receipt)
    from rfd3na.inference.input_parsing import DesignInputSpecification
    import rfd3na
    if not Path(rfd3na.__file__).resolve().is_relative_to(args.source.resolve()):
        raise ValueError('Imported source differs from reviewed editable checkout')
    if file_sha(args.prepared/'parser_template.pdb')!=PARSER_FIXTURE_SHA:raise ValueError('Parser fixture changed')
    spec={**case['specification'],'input':str((args.prepared/'parser_template.pdb').resolve())}
    atoms=DesignInputSpecification.safe_init(**spec).build()
    from rfd3na.transforms.util_transforms import assign_types_
    atoms=assign_types_(atoms)  # Same polymer annotation used by the native transform.
    required={'is_motif_atom_with_fixed_seq','is_motif_atom_with_fixed_coord','is_protein','is_rna'}
    if not required.issubset(atoms.get_annotation_categories()):
        raise ValueError('Native input lacks required conditioning annotations')
    if atoms.is_motif_atom_with_fixed_seq.any() or atoms.is_motif_atom_with_fixed_coord.any():
        raise ValueError('Native input unexpectedly fixes sequence or coordinates')
    counts={}
    for polymer, mask in [('protein',atoms.is_protein),('rna',atoms.is_rna)]:
        subset=atoms[mask]
        counts[polymer]=len(set(zip(subset.chain_id.tolist(),subset.res_id.tolist())))
    annotations=set(atoms.get_annotation_categories())
    if 'src_component' not in annotations:raise ValueError('Missing source-component provenance')
    components=sorted(set(str(x) for x in atoms.src_component))
    expected_components={str(length)+('R' if polymer=='rna' else 'P') for polymer,length in case['expected_polymers'].items()}
    print(json.dumps({'native_input_audit':{'source_components':components,'expected_components':sorted(expected_components),
        'polymer_residues':counts,'chain_counts':dict(Counter(atoms.chain_id.tolist())),
        'residue_atom_counts':dict(Counter(atoms.res_name.tolist())),
        'nonpolymer_atom_count':int((~(atoms.is_protein|atoms.is_rna)).sum()),
        'annotation_names':sorted(annotations)}}),flush=True)
    if set(components)!=expected_components or not (atoms.is_protein|atoms.is_rna).all():
        raise ValueError(f'Parser fixture audit disagrees: components={components}, expected={sorted(expected_components)}, nonpolymer_atoms={int((~(atoms.is_protein|atoms.is_rna)).sum())}')
    if len(set(atoms.chain_id.tolist()))!=len(case['expected_polymers']):raise ValueError('Generated chain count disagrees with explicit joint/monomer mode')
    for annotation in annotations:
        if annotation.startswith('is_motif') and atoms.get_annotation(annotation).any():
            raise ValueError('Unexpected motif atoms in synthetic input')
    counts={polymer:n for polymer,n in counts.items() if n}
    if counts!=case['expected_polymers']:
        raise ValueError(f'Native builder changed polymer counts: {counts}')
    chain_masks=[]
    for chain in sorted(set(atoms.chain_id.tolist())):
        part=atoms[atoms.chain_id==chain]
        chain_masks.append({'chain':chain,'atoms':len(part),
                            'fixed_sequence_atoms':int(part.is_motif_atom_with_fixed_seq.sum()),
                            'fixed_coordinate_atoms':int(part.is_motif_atom_with_fixed_coord.sum()),
                            'protein_atoms':int(part.is_protein.sum()),'rna_atoms':int(part.is_rna.sum())})
    out=fresh(args.output)
    receipt={'de_novo_source_components':components,'fixture_atoms_retained':0,'total_residues':sum(counts.values()),'chain_conditioning_masks':chain_masks,'source':source,'checkpoint':checkpoint,'prepared_manifest':manifest,
             'native_polymer_residues':counts,'atoms':len(atoms),
             'fixed_sequence_atoms':int(atoms.is_motif_atom_with_fixed_seq.sum()),
             'fixed_coordinate_atoms':int(atoms.is_motif_atom_with_fixed_coord.sum()),
             'cpu_only_input_build':True,'status':'passed'}
    write_json(out/'receipt.json',receipt)
    return receipt


def summarize_atoms(records, expected):
    """Independent sequence/coordinate checks on reader-neutral atom records."""
    chains={};issues=[]
    for record in records:
        chain,resid,resname,atom,xyz=record
        if not all(math.isfinite(float(x)) for x in xyz):issues.append('nonfinite_coordinates')
        residues=chains.setdefault(str(chain),{})
        if resid in residues and residues[resid]['resname'] != resname:
            issues.append('conflicting_residue_identity')
        residue=residues.setdefault(resid,{'resname':resname,'atoms':set()})
        if atom in residue['atoms']:issues.append('duplicate_atom')
        residue['atoms'].add(atom)
    summaries=[]
    for chain,residues in chains.items():
        residue_ids=list(residues)
        try:
            positions=[int(i) for i in residue_ids]
            if positions!=list(range(positions[0],positions[0]+len(positions))):issues.append('noncontiguous_residue_numbering')
            residue_offset=positions[0]-1
        except (ValueError,TypeError):
            residue_offset=None;issues.append('unmapped_insertion_or_residue_numbering')
        names=[r['resname'] for r in residues.values()]
        polymer='protein' if names and all(n in AA for n in names) else 'rna' if names and all(n in RNA for n in names) else 'unknown'
        alphabet=AA if polymer=='protein' else RNA
        sequence=''.join(alphabet.get(n,'?') for n in names)
        required={'N','CA','C','O'} if polymer=='protein' else {"P","C1'","C4'","O3'"}
        missing=sum(not required.issubset(r['atoms']) for r in residues.values())
        if polymer=='unknown':issues.append('unknown_or_mixed_residue_identity')
        if missing:issues.append('missing_backbone_atoms')
        summaries.append({'chain':chain,'polymer':polymer,'residues':len(names),'sequence':sequence,
                          'sequence_sha256':hashlib.sha256(sequence.encode()).hexdigest(),
                          'residue_offset':residue_offset,'residue_ids':residue_ids,
                          'atoms':sum(len(r['atoms']) for r in residues.values()),'missing_backbone_residues':missing})
    for polymer,length in expected.items():
        matches=[c for c in summaries if c['polymer']==polymer]
        if len(matches)!=1 or matches[0]['residues']!=length:issues.append('wrong_'+polymer+'_chain_count_or_length')
    if len(summaries)!=2:issues.append('unexpected_chain_count')
    return {'chains':summaries,'issues':sorted(set(issues)),'valid_two_polymer_design':not issues}


def extract_cif(path, expected, *, monomer=False):
    import gzip
    import io
    from biotite.structure.io.pdbx import CIFFile, get_structure
    text=gzip.open(path,'rt').read() if str(path).endswith('.gz') else Path(path).read_text()
    atoms=get_structure(CIFFile.read(io.StringIO(text)),model=1,use_author_fields=False)
    records=[(str(c),str(i)+str(ins),str(r),str(a),xyz) for c,i,ins,r,a,xyz in
             zip(atoms.chain_id,atoms.res_id,atoms.ins_code,atoms.res_name,atoms.atom_name,atoms.coord)]
    result=summarize_atoms(records,expected)
    if monomer:
        if set(expected) not in [{'protein'},{'rna'}]:raise ValueError('Monomer output mode requires one explicit polymer')
        if len(result['chains'])==1:
            result['issues']=[x for x in result['issues'] if x!='unexpected_chain_count']
        result['valid_single_polymer_design']=not result['issues']
        result['valid_two_polymer_design']=False
    return result


def native_run(args):
    """Official CLI engine construction, with resolved settings saved before sampling."""
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from rfd3na.engine import RFD3InferenceConfig, RFD3InferenceEngine
    from dotenv import load_dotenv
    load_dotenv(override=False)
    overrides=json.loads(args.overrides.read_text())
    with initialize_config_dir(config_dir=str(args.source.resolve()/'models/rfd3na/configs'),version_base='1.3'):
        cfg=compose(config_name='inference',overrides=overrides)
    cfg_dict=OmegaConf.to_container(cfg,resolve=True)
    run_keys={'inputs','n_batches','out_dir'}
    run_params={k:v for k,v in cfg_dict.items() if k in run_keys}
    init_params={k:v for k,v in cfg_dict.items() if k not in run_keys|{'_target_'}}
    engine=RFD3InferenceEngine(**RFD3InferenceConfig(**init_params))
    # Native run normalizes partial-diffusion settings before initialization.
    # Observe that call rather than moving model construction ahead of its preamble.
    original_initialize=engine.initialize
    captured=False
    def audited_initialize():
        nonlocal captured
        train_cfg=original_initialize()
        if not captured:
            resolved=OmegaConf.to_container(train_cfg,resolve=True)
            plugin=engine.trainer.fabric._precision
            dtypes={}
            for parameter in engine.trainer.state['model'].parameters():
                name=str(parameter.dtype);dtypes[name]=dtypes.get(name,0)+parameter.numel()
            write_json(args.runtime_output,{'resolved_inference_config':cfg_dict,
                'resolved_checkpoint_config':resolved,'fabric_precision_class':type(plugin).__name__,
                'fabric_precision_value':str(getattr(plugin,'precision',None)),
                'parameter_dtypes':dtypes})
            captured=True
        return train_cfg
    engine.initialize=audited_initialize
    torch.cuda.reset_peak_memory_stats()
    engine.run(**run_params)
    if not captured:raise RuntimeError('Native engine did not initialize; no model execution confirmed')
    runtime=json.loads(args.runtime_output.read_text())
    runtime.update(peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
    write_json(args.runtime_output,runtime)
    return {'status':'native_completed'}


def run(args):
    case=json.loads((args.prepared/'case.json').read_text());validate_case(case)
    manifest=json.loads((args.prepared/'manifest.json').read_text())
    if file_sha(args.prepared/'case.json')!=manifest['case_sha256'] or file_sha(args.prepared/'input.json')!=manifest['input_sha256']:
        raise ValueError('Prepared case changed')
    if json.loads((args.prepared/'input.json').read_text()) != {case['kind']:case['specification']}:
        raise ValueError('Native model input does not match audited case')
    if file_sha(args.prepared/'parser_template.pdb')!=PARSER_FIXTURE_SHA:raise ValueError('Parser fixture changed')
    source=verify_source(args.source);checkpoint=verify_checkpoint(args.checkpoint,args.checkpoint_receipt)
    cpu_receipt=json.loads(args.preflight_receipt.read_text())
    if cpu_receipt.get('status')!='passed' or cpu_receipt.get('prepared_manifest')!=manifest or cpu_receipt.get('source')!=source or cpu_receipt.get('checkpoint')!=checkpoint:
        raise ValueError('Required CPU preflight does not match current case/source/checkpoint')
    if args.samples<1 or args.steps<1:raise ValueError('Positive sampling budget required')
    out=fresh(args.output)
    import torch
    import rfd3na
    imported=Path(rfd3na.__file__).resolve()
    if not imported.is_relative_to(args.source.resolve()):
        raise ValueError('Imported RFD3NA must come from the reviewed editable checkout')
    if torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated GPU required')
    overrides=[f'inputs={args.prepared.resolve()/"input.json"}',
             f'out_dir={out.resolve()/"native"}',f'ckpt_path={args.checkpoint.resolve()}',
             f'seed={args.seed}',f'diffusion_batch_size={args.samples}','n_batches=1',
             f'inference_sampler.num_timesteps={args.steps}','read_sequence_from_sequence_head=False',
             'prevalidate_inputs=True','skip_existing=False','dump_trajectories=False','output_full_json=True']
    write_json(out/'native_overrides.json',overrides)
    command=[sys.executable,'-m','retro_gan.models.joint_diffusion','_native',
             '--source',str(args.source.resolve()),'--overrides',str(out.resolve()/'native_overrides.json'),
             '--runtime-output',str(out.resolve()/'resolved_runtime.json')]
    receipt={'task':'unchanged_independent_monomer_control' if case['kind']=='synthetic_monomer' else 'unchanged_joint_foundation_baseline','started_utc':datetime.now(timezone.utc).isoformat(),
             'source':source,'checkpoint':checkpoint,'prepared_manifest':manifest,'case':case,'seed':args.seed,
             'steps':args.steps,'samples':args.samples,'command':command,'adapted':False,
             'software':{x:importlib.metadata.version(x) for x in ['torch','rc-foundry','atomworks','biotite']},
             'gpu_name':torch.cuda.get_device_properties(0).name,'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory}
    write_json(out/'execution.json',receipt);started=time.monotonic()
    with (out/'native.log').open('w') as log:
        completed=subprocess.run(command,cwd=args.source,stdout=log,stderr=subprocess.STDOUT)
    receipt.update(exit_code=completed.returncode,elapsed_seconds=time.monotonic()-started)
    write_json(out/'execution.json',receipt)
    if completed.returncode:raise RuntimeError(f'Native RFD3NA failed; retained {out}/native.log')
    paths=sorted((out/'native').rglob('*.cif'))+sorted((out/'native').rglob('*.cif.gz'))
    designs=[]
    for path in paths:
        record={'file':str(path.relative_to(out)),'sha256':file_sha(path)}
        try:record.update(extract_cif(path,case['expected_polymers'],monomer=case['kind']=='synthetic_monomer'))
        except Exception as error:
            record.update(valid_two_polymer_design=False,issues=['output_parse_error'],parse_error=f'{type(error).__name__}: {error}')
        designs.append(record)
    evaluation={'attempted_samples':args.samples,'output_structures':len(designs),'designs':designs,
                'all_expected_outputs_valid':len(designs)==args.samples and all(x.get('valid_single_polymer_design' if case['kind']=='synthetic_monomer' else 'valid_two_polymer_design',False) for x in designs)}
    write_json(out/'design_verification.json',evaluation)
    write_json(out/'artifact_hashes.json',{str(p.relative_to(out)):file_sha(p) for p in out.rglob('*') if p.is_file()})
    if not evaluation['all_expected_outputs_valid']:raise ValueError('Joint-design output validation failed; all native outputs preserved')
    return evaluation


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='stage',required=True)
    p=sub.add_parser('prepare');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--parser-template',type=Path,default=Path(__file__).resolve().parents[3]/'configs/joint_codesign/upstream/AMP.pdb')
    p.add_argument('--protein-length',type=int,default=80);p.add_argument('--rna-length',type=int,default=40)
    p.add_argument('--mode',choices=['joint','protein_only','rna_only'],default='joint')
    for stage in ['preflight','run']:
        p=sub.add_parser(stage)
        for field in ['prepared','source','checkpoint','checkpoint-receipt','output']:
            p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--preflight-receipt',type=Path,required=True)
    p.add_argument('--seed',type=int,default=17);p.add_argument('--samples',type=int,default=1)
    p.add_argument('--steps',type=int,default=100)
    p=sub.add_parser('_native',help=argparse.SUPPRESS)
    for field in ['source','overrides','runtime-output']:p.add_argument('--'+field,type=Path,required=True)
    args=parser.parse_args();print(json.dumps({'prepare':prepare,'preflight':preflight,'run':run,'_native':native_run}[args.stage](args),indent=2))

if __name__=='__main__':main()
