"""Pinned RFD4 joint baseline: CPU provenance/input gate before native inference."""
from __future__ import annotations
import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from .joint_diffusion import file_sha, fresh, write_json, AA, RNA

SOURCE_COMMIT = 'db115afc6ebd9e00157e22151dda3dea94b8f183'
HF_REVISION = '5ec66c399bf0b48727ab24e6b298dcf33864fa07'
SCAFFOLD_SHA = 'a35d1f1c92e17fdb43a833915f76b9e78e93d892e551419cb8fc35d101927c82'
BUNDLE_HASHES = {
    'model.safetensors':'5b549dd61adb2f6c6b5cb95bda13f40f5e31556b4e6c755edc0ca6f011c68fb0',
    'config.json':'154ea927ab8005b7eac2d047a792147fb4606ab4878e496aa8414b6b40dad368',
}
PROTEIN_ATOMS = ['N','CA','C','O','CB']
RNA_ATOMS = ['P','OP1','OP2',"O5'","C5'","C4'","O4'","C3'","O3'","C2'","O2'","C1'",'N9','C8','N7','C5','C6','N6','N1','C2','N3','C4']


def verify_release(source, bundle):
    source=Path(source).resolve();bundle=Path(bundle).resolve()
    commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    if commit!=SOURCE_COMMIT:raise ValueError('RFD4 source commit mismatch')
    if subprocess.check_output(['git','-C',str(source),'status','--porcelain','--untracked-files=no'],text=True).strip():
        raise ValueError('Pinned RFD4 source has tracked modifications')
    for name,sha in BUNDLE_HASHES.items():
        if file_sha(bundle/name)!=sha:raise ValueError(f'Pinned bundle hash mismatch: {name}')
    return {'repository':'https://github.com/RosettaCommons/RFD4-Proteina','commit':commit,
            'model_repository':'https://huggingface.co/nvidia/RFD4-Proteina','model_revision':HF_REVISION,
            'bundle_sha256':BUNDLE_HASHES,'code_license_sha256':file_sha(source/'LICENSE'),
            'model_license_sha256':file_sha(bundle/'LICENSE')}


def placeholder_pdb(protein_length, rna_length, *, alternate=False):
    """Invented placeholders only; neither coordinates nor Ala/A identity may be conditioned."""
    if any(type(n) is not int or not 1<=n<=999 for n in [protein_length,rna_length]):
        raise ValueError('Placeholder polymer lengths must be integers from 1 to 999')
    lines=[];serial=0
    polymers=[('A',protein_length,'ALA',PROTEIN_ATOMS),('B',rna_length,'A',RNA_ATOMS)]
    if alternate:
        polymers=[('A',protein_length,'SER',PROTEIN_ATOMS+['OG']),('B',rna_length,'G',RNA_ATOMS[:12]+['N9','C8','N7','C5','C6','O6','N1','C2','N2','N3','C4'])]
    for chain,n,resname,names in polymers:
        for resid in range(1,n+1):
            for i,name in enumerate(names):
                serial+=1
                # Arbitrary finite coordinates, explicitly absent from all conditioning channels.
                x=float(resid*3);y=float(i);z=0. if chain=='A' else 20.
                if alternate:x,y,z=-y+73.,z-41.,x*1.25+17.
                element=name[0]
                lines.append(f'ATOM  {serial:5d} {name:^4s} {resname:>3s} {chain}{resid:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}          {element:>2s}  ')
        lines.append('TER')
    return '\n'.join(lines+['END'])+'\n'


def audit_free_atoms(atoms, expected):
    import numpy as np
    from atomworks.ml.conditions import C_SEQ, C_CRD
    result=[];counts=Counter()
    for chain in sorted(set(atoms.chain_id.tolist())):
        part=atoms[atoms.chain_id==chain]
        residues=set(zip(part.res_id.tolist(),part.res_name.tolist()))
        names={name for _,name in residues}
        if names and names.issubset(AA):polymer='protein'
        elif names and names.issubset(RNA):polymer='rna'
        else:raise ValueError(f'Unexpected placeholder identities: {names}')
        counts[polymer]+=len(residues)
        flags={}
        for condition in [C_SEQ,C_CRD]:
            actual=condition.annotation(part,default='generate')
            default=condition.default_annotation(part)
            if not np.array_equal(actual,default,equal_nan=np.issubdtype(np.asarray(actual).dtype,np.inexact)):
                raise ValueError(f'{condition.name} is unexpectedly conditioned on chain {chain}')
            flags[condition.name]=0
        result.append({'chain':chain,'polymer':polymer,'residues':len(residues),'atoms':len(part),'conditioned_atoms':flags})
    if len(result)!=2 or dict(counts)!=expected:raise ValueError(f'Wrong placeholder polymers/counts: {dict(counts)}')
    return result


def preflight(args):
    release=verify_release(args.source,args.bundle)
    import numpy as np
    import torch
    import rfproteina
    import rfproteina.conditions  # register RFD4 annotations before parsing
    from atomworks.io import parse
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from atomworks.io.utils.io_utils import to_cif_file
    from atomworks.ml.conditions import C_SEQ,C_CRD
    from rfproteina.utils.parse_presets import ANNOTATED_CIF
    from rfproteina.proteina import Proteina
    if not Path(rfproteina.__file__).resolve().is_relative_to(args.source.resolve()):
        raise ValueError('Imported RFD4 differs from pinned editable source')
    out=fresh(args.output)
    if args.protein_length!=80 or args.rna_length!=38:raise ValueError('Approved scaffold subset is exactly 80 protein/38 RNA')
    if file_sha(args.scaffold)!=SCAFFOLD_SHA:raise ValueError('Development scaffold source hash mismatch')
    selected=[]
    for line in args.scaffold.read_text().splitlines():
        if line.startswith('ATOM') and (line[21]=='B' or (line[21]=='A' and int(line[22:26])<=80)):
            selected.append(line)
    (out/'placeholder.pdb').write_text('\n'.join(selected+['END'])+'\n')
    atoms=as_atom_array_plus(parse(out/'placeholder.pdb',config=ANNOTATED_CIF.replace(load_standard_annotations=False))['assemblies']['1'][0])
    for condition in [C_SEQ,C_CRD]:
        condition.set_annotation_from_ground_truth(atoms,np.zeros(len(atoms),dtype=bool))
    expected={'protein':args.protein_length,'rna':args.rna_length}
    before=audit_free_atoms(atoms,expected)
    to_cif_file(atoms,str(out/'input.cif'),save_standard_annotations=True,chain_disambiguation='chain_iid')
    restored=as_atom_array_plus(parse(out/'input.cif',config=ANNOTATED_CIF)['assemblies']['1'][0])
    after=audit_free_atoms(restored,expected)
    torch.set_num_threads(args.threads)
    model=Proteina.from_pretrained(args.bundle,local_files_only=True,device='cpu',nn_overrides={'attention_type':'torch'})
    state=model.state_dict()
    roots=Counter(k.split('.')[0] for k in state)
    if not roots.get('nn') or not roots.get('autoencoder') or model.autoencoder is None:
        raise ValueError('Strict bundle load must contain both denoiser and autoencoder')
    from .joint_rfd4_invariance import assert_free_conditions, audit_native_condition_encoding
    full_condition_audit=assert_free_conditions(restored)
    alternate_lines=[];changes={'protein_residues':set(),'rna_residues':set()}
    for line in selected:
        chain=line[21];resname=line[17:20].strip();atom=line[12:16].strip()
        if chain=='A':
            if atom not in {'N','CA','C','O'}:continue
            if resname!='GLY':changes['protein_residues'].add(int(line[22:26]))
            line=line[:17]+'GLY'+line[20:]
        elif resname=='A':
            changes['rna_residues'].add(int(line[22:26]))
            line=line[:17]+'  G'+line[20:]
            if atom=='N6':line=line[:12]+' O6 '+line[16:76]+' O'+line[78:]
        x,y,z=[float(line[k:k+8]) for k in (30,38,46)]
        jitter=(len(alternate_lines)%7)*.001
        x,y,z=-y+73.+jitter,z-41.,-x+17.
        line=line[:30]+f'{x:8.3f}{y:8.3f}{z:8.3f}'+line[54:]
        alternate_lines.append(line)
    if not all(changes.values()):raise ValueError('Invariance challenge must change both polymer identities')
    (out/'alternate_placeholder.pdb').write_text('\n'.join(alternate_lines+['END'])+'\n')
    alternate=as_atom_array_plus(parse(out/'alternate_placeholder.pdb',config=ANNOTATED_CIF.replace(load_standard_annotations=False))['assemblies']['1'][0])
    for condition in [C_SEQ,C_CRD]:condition.set_annotation_from_ground_truth(alternate,np.zeros(len(alternate),dtype=bool))
    to_cif_file(alternate,str(out/'alternate_input.cif'),save_standard_annotations=True,chain_disambiguation='chain_iid')
    invariance=audit_native_condition_encoding(model,out/'input.cif',out/'alternate_input.cif')
    receipt={'status':'passed','all_condition_audit':full_condition_audit,'invariance_audit':invariance,'scope':'Full-noise joint baseline with fully masked 9E8Z development scaffold; no functional retron claim','scaffold_source_sha256':SCAFFOLD_SHA,'scaffold_subset':'RT observed residues 1-80 of renumbered 9E8Z fragment; all38 deposited processed RNA nucleotides','invariance_identity_changes':{k:len(v) for k,v in changes.items()},'invariance_challenge_scope':'GLY protein backbone and A-to-G RNA with unchanged observed atoms except N6-to-O6; not a claimed physical alternate molecule',
        'release':release,'input_sha256':file_sha(out/'input.cif'),'placeholder_sha256':file_sha(out/'placeholder.pdb'),
        'expected_polymers':expected,'before_serialization_masks':before,'roundtrip_masks':after,
        'strict_paired_model_and_autoencoder_loaded':True,'state_tensor_roots':dict(roots),
        'total_parameters':sum(p.numel() for p in model.parameters()),
        'autoencoder_parameters':sum(p.numel() for p in model.autoencoder.parameters()),
        'autoencoder_latent_dim':model.autoencoder.latent_dim,
        'nn_overrides':{'attention_type':'torch'},'software':{'python':sys.version,'torch':torch.__version__,
        'atomworks':importlib.metadata.version('atomworks'),'peft':importlib.metadata.version('peft')},
        'implementation_sha256':file_sha(Path(__file__)),'cpu_only':True}
    write_json(out/'receipt.json',receipt)
    print(json.dumps(receipt),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('preflight');q.add_argument('--source',type=Path,required=True);q.add_argument('--bundle',type=Path,required=True)
    q.add_argument('--output',type=Path,required=True);q.add_argument('--protein-length',type=int,default=80);q.add_argument('--rna-length',type=int,default=38);q.add_argument('--scaffold',type=Path,required=True)
    q.add_argument('--threads',type=int,default=2);q.set_defaults(func=preflight)
    args=p.parse_args();args.func(args)

if __name__=='__main__':main()
