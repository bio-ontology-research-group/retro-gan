#!/usr/bin/env python
"""Select observed contiguous public polymer segments solely as fully hidden parser fixtures."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from retro_gan.evaluation.joint_structure import read_atoms,AA,RNA
from retro_gan.models.joint_diffusion import file_sha,fresh,write_json

SIDECHAINS={
 'GLY':'','ALA':'CB','VAL':'CB CG1 CG2','LEU':'CB CG CD1 CD2','ILE':'CB CG1 CG2 CD1',
 'SER':'CB OG','THR':'CB OG1 CG2','CYS':'CB SG','MET':'CB CG SD CE','PRO':'CB CG CD',
 'ASP':'CB CG OD1 OD2','ASN':'CB CG OD1 ND2','GLU':'CB CG CD OE1 OE2','GLN':'CB CG CD OE1 NE2',
 'LYS':'CB CG CD CE NZ','ARG':'CB CG CD NE CZ NH1 NH2','HIS':'CB CG ND1 CD2 CE1 NE2',
 'PHE':'CB CG CD1 CD2 CE1 CE2 CZ','TYR':'CB CG CD1 CD2 CE1 CE2 CZ OH',
 'TRP':'CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2'}
BASES={'A':'N9 C8 N7 C5 C6 N6 N1 C2 N3 C4','G':'N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4',
       'C':'N1 C2 O2 N3 C4 N4 C5 C6','U':'N1 C2 O2 N3 C4 O4 C5 C6'}
RNA_CORE=set("P OP1 OP2 O5' C5' C4' O4' C3' O3' C2' O2' C1'".split())
SOURCES={'protein':('1dp0','7b7d42ac815821da8d4f52591be38d46f2ed568f1b652b58c4fe9216529d871a',585),
         'rna':('4ybb','9ca44cd8449fb34b29cf3a84e58c798faee5102a8eefe1a09dca144915b72265',225)}


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 out=fresh(a.output);records=[]
 for polymer,(pdb,sha,minimum) in SOURCES.items():
  source=a.source_data/(pdb+'.cif.gz')
  if file_sha(source)!=sha:raise ValueError('Pinned public coordinate hash changed')
  atoms,discarded=read_atoms(source);residues=defaultdict(dict)
  for (chain,pos,atom),row in atoms.items():residues[chain].setdefault(pos,{})[atom]=row
  candidates=[]
  for chain,rows in residues.items():
   run=[]
   for position,row in sorted(rows.items()):
    name=next(iter(row.values()))['residue']
    required=set('N CA C O'.split())|set(SIDECHAINS[name].split()) if polymer=='protein' and name in SIDECHAINS else RNA_CORE|set(BASES[name].split()) if polymer=='rna' and name in BASES else None
    okay=required is not None and required.issubset(row)
    if okay and run and position==run[-1]+1:
     previous=rows[run[-1]];left,right=('C','N') if polymer=='protein' else ("O3'",'P')
     distance=float(np.linalg.norm(np.array(previous[left]['xyz'])-row[right]['xyz']))
     okay=.8<distance<=2.
    if not okay or (run and position!=run[-1]+1):
     if run:candidates.append((len(run),chain,run[0],run[-1]))
     run=[]
    if okay:run.append(position)
   if run:candidates.append((len(run),chain,run[0],run[-1]))
  candidates.sort(key=lambda r:(-r[0],r[1],r[2]))
  if not candidates or candidates[0][0]<minimum:raise ValueError(f'No complete physical {polymer} run of{minimum} residues; best={candidates[:5]}')
  length,chain,start,end=candidates[0];target='A' if polymer=='protein' else 'B';lines=[];mapping=[];sequence=[]
  serial=0
  for old in range(start,end+1):
   row=residues[chain][old];name=next(iter(row.values()))['residue'];sequence.append(AA[name] if polymer=='protein' else RNA[name])
   mapping.append({'new_position':old-start+1,'source_chain':chain,'source_label_seq_id':old,'source_residue':name})
   for atom,info in row.items():
    serial+=1;x,y,z=info['xyz'];pos=old-start+1
    lines.append(f'ATOM  {serial:5d} {atom:^4s} {name:>3s} {target}{pos:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{info["occupancy"]:6.2f}{info["bfactor"]:6.2f}          {info["element"]:>2s}  ')
  path=out/(polymer+'.pdb');path.write_text('\n'.join(lines+['END'])+'\n')
  (out/(polymer+'_mapping.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in mapping))
  records.append({'polymer':polymer,'source_pdb':pdb.upper(),'source_url':f'https://files.rcsb.org/download/{pdb.upper()}.cif.gz',
   'source_sha256':sha,'source_chain':chain,'source_start':start,'source_end':end,'length':length,'sequence':''.join(sequence),
   'file':path.name,'sha256':file_sha(path),'mapping_sha256':file_sha(out/(polymer+'_mapping.jsonl')),
   'all_canonical_heavy_atoms_observed':True,'internal_polymer_bonds_angstrom':'>0.8 and <=2.0',
   'source_discarded_hydrogen_altloc_or_zero_occupancy_atoms':len(discarded),'other_candidate_runs':[list(r) for r in candidates[:8]]})
 manifest={'status':'physical_fixtures_selected_pending_native_mask_and_invariance_gates','purpose':'Parsing/shape fixtures only: no retron label, no training target, no visible sequence or coordinate conditioning',
           'selection':'Longest contiguous canonical full-heavy-atom observed run; lexical chain/start ties; no coordinates repaired','sources':records,'script_sha256':file_sha(__file__)}
 write_json(out/'manifest.json',manifest);print(json.dumps({r['polymer']:r['length'] for r in records}),flush=True)
if __name__=='__main__':main()
