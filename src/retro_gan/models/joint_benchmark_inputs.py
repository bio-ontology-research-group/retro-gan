"""Physical, fully hidden public parsing fixtures for joint and monomer RFD4 paths."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path

from .joint_diffusion import AA, RNA, file_sha, fresh, write_json
from .joint_rfd4 import verify_release

FIXTURE_HASHES = {
    'protein': 'c2f7cbea974f93bb6304a16b11213acd7c8d94cd42135b06a296c208f09d3a33',
    'rna': '17b7ae6f4cc0f03ff72d0391bb55f345e76b72d1c4f3059f303a209e22e1cd3b',
}


def renumber_atom_serials(lines):
    """Only replace PDB atom serial columns; preserve every molecular field exactly."""
    if len(lines)>99999 or any(not line.startswith('ATOM  ') for line in lines):
        raise ValueError('Expected ATOM-only input within the PDB serial limit')
    return [line[:6]+f'{serial:5d}'+line[11:] for serial,line in enumerate(lines,1)]


def fixture_lines(directory, expected):
    if not expected or any(k not in FIXTURE_HASHES or type(n) is not int or n < 1 for k,n in expected.items()):
        raise ValueError('Positive explicit protein and/or RNA lengths required')
    lines=[];provenance=[]
    manifest=json.loads((directory/'manifest.json').read_text())
    for polymer,length in expected.items():
        record=next(r for r in manifest['sources'] if r['polymer']==polymer)
        path=directory/(polymer+'.pdb')
        if file_sha(path)!=FIXTURE_HASHES[polymer] or record['sha256']!=FIXTURE_HASHES[polymer]:
            raise ValueError('Physical fixture hash mismatch')
        if record['length']<length:raise ValueError('Requested length exceeds contiguous observed fixture')
        selected=[line for line in path.read_text().splitlines() if line.startswith('ATOM') and int(line[22:26])<=length]
        if {int(line[22:26]) for line in selected}!=set(range(1,length+1)):
            raise ValueError('Fixture prefix has missing or repeated residue numbering')
        # A rigid chain translation prevents accidental cross-chain bonds; no internal geometry changes.
        for line in selected:
            if polymer=='rna':
                x=float(line[30:38])+500.
                line=line[:30]+f'{x:8.3f}'+line[38:]
            lines.append(line)
        provenance.append({**record,'used_prefix_length':length,'coordinate_change':'rigid +500 angstrom x translation' if polymer=='rna' else 'none'})
    return renumber_atom_serials(lines),provenance


def alternate_lines(lines):
    result=[];changed=Counter()
    for line in lines:
        residue=line[17:20].strip();atom=line[12:16].strip()
        if residue in AA:
            if atom not in {'N','CA','C','O'}:continue
            if residue!='GLY':changed['protein']+=1
            line=line[:17]+'GLY'+line[20:]
        elif residue=='A':
            changed['rna']+=1
            line=line[:17]+'  G'+line[20:]
            if atom=='N6':line=line[:12]+' O6 '+line[16:76]+' O'+line[78:]
        x,y,z=[float(line[k:k+8]) for k in (30,38,46)]
        line=line[:30]+f'{-y+73.:8.3f}{z-41.:8.3f}{-x+17.:8.3f}'+line[54:]
        result.append(line)
    return renumber_atom_serials(result),dict(changed)


def audit_polymers(atoms, expected):
    from .joint_rfd4_invariance import assert_free_conditions
    counts=Counter();chains=[]
    for chain in sorted(set(atoms.chain_id.tolist())):
        part=atoms[atoms.chain_id==chain]
        residues=set(zip(part.res_id.tolist(),part.res_name.tolist()))
        names={name for _,name in residues}
        polymer='protein' if names and names.issubset(AA) else 'rna' if names and names.issubset(RNA) else None
        if polymer is None:raise ValueError('Unexpected noncanonical or nonpolymer input')
        positions={pos for pos,_ in residues}
        if len(positions)!=len(residues) or positions!=set(range(1,len(residues)+1)):
            raise ValueError('Input residue indexing is not contiguous')
        counts[polymer]+=len(residues)
        chains.append({'chain':chain,'polymer':polymer,'residues':len(residues),'atoms':len(part),'residue_offset':0})
    if dict(counts)!=expected or len(chains)!=len(expected):raise ValueError('Actual native polymer layout differs from explicit request')
    return {'chains':chains,'conditions':assert_free_conditions(atoms)}


def prepare(args):
    import numpy as np
    import torch
    import rfproteina
    import rfproteina.conditions
    from atomworks.io import parse
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from atomworks.io.utils.io_utils import to_cif_file
    from atomworks.ml.conditions import C_SEQ,C_CRD
    from rfproteina.utils.parse_presets import ANNOTATED_CIF
    from rfproteina.proteina import Proteina
    from .joint_rfd4_invariance import audit_native_condition_encoding
    release=verify_release(args.source,args.bundle)
    if not Path(rfproteina.__file__).resolve().is_relative_to(args.source.resolve()):raise ValueError('Imported source mismatch')
    if min(args.protein_length,args.rna_length)<0:raise ValueError('Negative length')
    expected={k:n for k,n in [('protein',args.protein_length),('rna',args.rna_length)] if n}
    lines,provenance=fixture_lines(args.fixtures,expected)
    alternate,changes=alternate_lines(lines)
    if set(changes)!=set(expected):raise ValueError('Challenge must change identities of every present polymer')
    out=fresh(args.output);audits=[]
    for stem,content in [('input',lines),('alternate_input',alternate)]:
        pdb=out/(stem+'.pdb');pdb.write_text('\n'.join(content+['END'])+'\n')
        atoms=as_atom_array_plus(parse(pdb,config=ANNOTATED_CIF.replace(load_standard_annotations=False))['assemblies']['1'][0])
        for condition in [C_SEQ,C_CRD]:condition.set_annotation_from_ground_truth(atoms,np.zeros(len(atoms),dtype=bool))
        before=audit_polymers(atoms,expected)
        cif=out/(stem+'.cif')
        to_cif_file(atoms,str(cif),save_standard_annotations=True,chain_disambiguation='chain_iid')
        restored=as_atom_array_plus(parse(cif,config=ANNOTATED_CIF)['assemblies']['1'][0])
        audits.append({'before':before,'roundtrip':audit_polymers(restored,expected)})
    torch.set_num_threads(args.threads)
    model=Proteina.from_pretrained(args.bundle,local_files_only=True,device='cpu',nn_overrides={'attention_type':'torch'})
    invariance=audit_native_condition_encoding(model,out/'input.cif',out/'alternate_input.cif')
    receipt={'status':'passed','scope':'Unconditional joint generation' if len(expected)==2 else 'Independent native single-polymer generation',
        'fixture_purpose':'Public physical parsing/shape fixtures only, not training labels or visible template conditions',
        'release':release,'expected_polymers':expected,'input_sha256':file_sha(out/'input.cif'),
        'physical_fixture_manifest_sha256':file_sha(args.fixtures/'manifest.json'),'fixture_sources':provenance,
        'atom_serial_policy':'Globally contiguous 1-based ATOM serials after chain concatenation and after alternate atom filtering; all other molecular fields unchanged by renumbering',
        'mask_audits':audits,'invariance_audit':invariance,'invariance_identity_changed_atom_counts':changes,
        'alternate_scope':'Identity and rigid-coordinate challenge, not a physical alternate molecule claim',
        'full_noise_required_at_inference':True,'cpu_only':True,'torch_version':torch.__version__,
        'implementation_sha256':file_sha(Path(__file__))}
    write_json(out/'receipt.json',receipt)
    print(json.dumps({'status':'passed','expected_polymers':expected,'output':str(out)}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','bundle','fixtures','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--protein-length',type=int,default=0);p.add_argument('--rna-length',type=int,default=0)
    p.add_argument('--threads',type=int,default=8)
    prepare(p.parse_args())

if __name__=='__main__':main()
