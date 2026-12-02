#!/usr/bin/env python3
"""Create an auditable gap-free RT/processed-RNA scaffold, excluding DNA explicitly."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from Bio.PDB import PDBIO
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Structure import Structure
from Bio.PDB.Model import Model
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue
from Bio.PDB.Atom import Atom

REQUIRED={'A':{'N','CA','C','O'},'B':{'P',"O5'","C5'","C4'","C3'","O3'","C1'","O4'","C2'","O2'"}}


SIDECHAIN = {'A':'CB','R':'CB CG CD NE CZ NH1 NH2','N':'CB CG OD1 ND2','D':'CB CG OD1 OD2','C':'CB SG','Q':'CB CG CD OE1 NE2','E':'CB CG CD OE1 OE2','G':'','H':'CB CG ND1 CD2 CE1 NE2','I':'CB CG1 CG2 CD1','L':'CB CG CD1 CD2','K':'CB CG CD CE NZ','M':'CB CG SD CE','F':'CB CG CD1 CD2 CE1 CE2 CZ','P':'CB CG CD','S':'CB OG','T':'CB OG1 CG2','W':'CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2','Y':'CB CG CD1 CD2 CE1 CE2 CZ OH','V':'CB CG1 CG2'}
RNA_BASE = {'A':'N9 C8 N7 C5 C6 N6 N1 C2 N3 C4','G':'N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4','C':'N1 C2 O2 N3 C4 N4 C5 C6','U':'N1 C2 O2 N3 C4 O4 C5 C6'}


def atom_completeness(mapping):
 missing=[]
 for row in mapping:
  chain,letter=row['canonical_chain'],row['sequence_letter']
  expected=set(('N CA C O '+SIDECHAIN[letter]).split()) if chain=='A' else REQUIRED['B'] | {'OP1','OP2'} | set(RNA_BASE[letter].split())
  absent=sorted(expected-set(row['atom_names']))
  if absent:missing.append({'canonical_chain':chain,'canonical_residue':row['canonical_residue'],'missing_canonical_heavy_atoms':absent})
 return missing


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('data/structure_reference'));p.add_argument('--pdb',default='9E8Z');p.add_argument('--rt-chain',default='C');p.add_argument('--rna-chain',default='E');p.add_argument('--output',type=Path,default=Path('data/structure_reference/pilot_9e8z'));a=p.parse_args()
 if a.output.exists():raise ValueError('Output must be new')
 source=a.root/'coordinates'/(a.pdb+'.cif.gz');metadata=json.loads((a.root/'metadata'/(a.pdb+'.json')).read_text())
 with gzip.open(source,'rt') as handle:d=MMCIF2Dict(handle)
 selected={a.rt_chain:'A',a.rna_chain:'B'};raw={k:{} for k in selected};excluded={};auth={};eidmap={};discarded=[]
 keys=['label_asym_id','auth_asym_id','label_entity_id','label_seq_id','label_comp_id','label_atom_id','type_symbol','Cartn_x','Cartn_y','Cartn_z','occupancy','B_iso_or_equiv','pdbx_PDB_model_num','label_alt_id','auth_seq_id','pdbx_PDB_ins_code']
 for atoms in zip(*(d['_atom_site.'+k] for k in keys)):
  c,au,eid,seq,comp,name,el,x,y,z,occ,b,model,alt,aseq,icode=atoms
  if model!='1':continue
  if c not in selected:excluded[c]=eid;continue
  if seq in ('.','?') or float(occ)<=0 or el in ('H','D') or alt not in ('.','?','A'):
   discarded.append({'chain':c,'seq_id':seq,'atom':name,'reason':'unmodeled_or_zero_occupancy_or_hydrogen_or_alternate'});continue
  auth[c]=au;eidmap[c]=eid
  residue=raw[c].setdefault(int(seq),{'comp':comp,'auth_seq_id':aseq,'insertion_code':icode,'atoms':{}})
  if name in residue['atoms']:raise ValueError('Duplicate selected atom')
  residue['atoms'][name]=(el,[float(x),float(y),float(z)],float(occ),float(b))
 structure=Structure(a.pdb);model=Model(0);structure.add(model);mapping=[];chain_info=[];serial=1
 for original,canonical in selected.items():
  chain=Chain(canonical);model.add(chain);positions=sorted(raw[original]);entity=json.loads((a.root/'entities'/(a.pdb+'_'+eidmap[original]+'.json')).read_text());poly=entity['entity_poly'];sequence=poly['pdbx_seq_one_letter_code_can'].replace('\n','').replace(' ','')
  if poly['type']!=('polypeptide(L)' if canonical=='A' else 'polyribonucleotide'):raise ValueError('Unexpected polymer type; DNA is not RNA')
  if positions!=list(range(positions[0],positions[-1]+1)):raise ValueError('Internal unresolved residues: cannot concatenate across gaps')
  observed=''.join(sequence[i-1] for i in positions)
  for new_id,old_id in enumerate(positions,1):
   source_res=raw[original][old_id];missing=REQUIRED[canonical]-set(source_res['atoms'])
   if missing:raise ValueError(f'Missing required backbone atoms at {original}:{old_id}: {missing}')
   residue=Residue((' ',new_id,' '),source_res['comp'],'');chain.add(residue)
   for name,(element,coord,occupancy,bfactor) in source_res['atoms'].items():
    fullname=(name if len(name)==4 else ' '+name.ljust(3))
    residue.add(Atom(name,np.array(coord),bfactor,occupancy,' ',fullname,serial,element=element));serial+=1
   mapping.append({'canonical_chain':canonical,'canonical_residue':new_id,'source_label_asym_id':original,'source_auth_asym_id':auth[original],'source_entity_id':eidmap[original],'source_label_seq_id':old_id,'source_auth_seq_id':source_res['auth_seq_id'],'source_insertion_code':source_res['insertion_code'],'residue_name':source_res['comp'],'sequence_letter':sequence[old_id-1],'atom_names':sorted(source_res['atoms'])})
  chain_info.append({'canonical_chain':canonical,'source_label_asym_id':original,'source_auth_asym_id':auth[original],'entity_id':eidmap[original],'polymer_type':poly['type'],'sequence':observed,'sequence_sha256':hashlib.sha256(observed.encode()).hexdigest(),'included_residues':len(positions),'deposited_length':len(sequence),'source_label_range':[positions[0],positions[-1]],'omitted_terminal_label_positions':[i for i in range(1,len(sequence)+1) if i not in raw[original]],'internal_residue_gaps':[],'required_backbone_atoms':sorted(REQUIRED[canonical]),'missing_required_backbone_atoms':[]})
 a.output.mkdir(parents=True);io=PDBIO();io.set_structure(structure);io.save(str(a.output/'input.pdb'))
 (a.output/'residue_mapping.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in mapping))
 (a.output/'sequences.fasta').write_text(''.join(f">{r['canonical_chain']}\n{r['sequence']}\n" for r in chain_info))
 contacts=[json.loads(x) for x in (a.root/'rna_rt_contacts.jsonl').read_text().splitlines()];contacts=[r for r in contacts if r['pdb_id']==a.pdb and r['rt']['chain']==a.rt_chain and r['rna']['chain']==a.rna_chain]
 (a.output/'source_contacts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in contacts))
 manifest={'pdb_id':a.pdb,'source_title':metadata['struct']['title'],'source_url':f'https://files.rcsb.org/download/{a.pdb}.cif.gz','original_full_complex_path':str(source),'original_full_complex_sha256':sha(source),'citation_doi':metadata.get('rcsb_primary_citation',{}).get('pdbx_database_id_DOI'),'initial_release_date':metadata['rcsb_accession_info']['initial_release_date'],'license':'CC0-1.0','chains':chain_info,'excluded_original_chains':excluded,'discarded_selected_chain_atoms':discarded,'missing_canonical_heavy_atoms':atom_completeness(mapping),'alternate_location_policy':'first_model_positive_occupancy_blank_or_A_only; excluded atoms listed; no inferred coordinates','RNA_RT_observed_residue_contacts':len(contacts),'RNA_scope':'processed_msrRNA_product_state_not_full_precursor','RT_scope':'observed_contiguous_resolved_segment_terminal_omissions_recorded','scaffold_role':'exposed_native_template_for_joint_partial_diffusion_feasibility','native_target_role':'same_exposed_native_coordinates_not_an_independent_withheld_target','design_policy':'both_RT_and_RNA_sequence_and_coordinates_free_to_change_under_shared_scaffold_conditioning; no_unconditional_generation_claim','context_limit':'Native DNA and effector proteins removed from generator input, but source complex retained. The remaining pose is not evidence for an autonomous binary complex.','files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in a.output.iterdir()}}
 (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'output':str(a.output),'chains':[(c['canonical_chain'],c['included_residues']) for c in chain_info],'contacts':len(contacts)},indent=2))

if __name__=='__main__':main()
