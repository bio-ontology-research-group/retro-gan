#!/usr/bin/env python3
"""Audit experimental retron entities, resolved residues, and RNA-only contacts.
Requires Biopython 1.86 and NumPy. No predicted structures or polymer relabeling.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import Bio
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB import NeighborSearch
from Bio.PDB.Atom import Atom


def protein_role(description, title):
    if 'group ii intron' in title.lower(): return 'excluded_group_II_intron_maturase'
    text=description.lower()
    if ('reverse transcriptase' in text or 'rna-directed dna polymerase' in text
        or text=='retron ec67 protein' or text=='retron'):
        return 'retron_RT_or_RT_effector_fusion'
    return 'other_protein_or_effector'


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('data/structure_reference'));p.add_argument('--contact-cutoff',type=float,default=4.5);a=p.parse_args();root=a.root
 entries=[];entities=[];chains=[];contact_records=[];bonds=[]
 for path in sorted((root/'metadata').glob('*.json')):
  pdb=path.stem;entry=json.loads(path.read_text());title=entry['struct']['title'];cif=root/'coordinates'/(pdb+'.cif.gz')
  entity_map={}
  for ep in sorted((root/'entities').glob(pdb+'_*.json')):
   e=json.loads(ep.read_text());ident=e['rcsb_polymer_entity_container_identifiers'];poly=e['entity_poly'];eid=ident['entity_id'];kind=poly['type'];desc=e['rcsb_polymer_entity']['pdbx_description'];seq=poly['pdbx_seq_one_letter_code_can'].replace('\n','').replace(' ','')
   role=protein_role(desc,title) if kind=='polypeptide(L)' else ('RNA' if kind=='polyribonucleotide' else ('DNA' if kind=='polydeoxyribonucleotide' else 'mixed_or_other_polymer'))
   row={'pdb_id':pdb,'entity_id':eid,'description':desc,'polymer_type':kind,'role':role,'sequence':seq,'sequence_sha256':hashlib.sha256(seq.encode()).hexdigest(),'deposited_length':len(seq),'label_asym_ids':ident['asym_ids'],'auth_asym_ids':ident['auth_asym_ids'],'reference_accessions':ident.get('reference_sequence_identifiers',[]),'mutation_description':e['rcsb_polymer_entity'].get('pdbx_mutation'),'resolved_chain_counts':[]}
   entity_map[eid]=row;entities.append(row)
  rt_ids={k for k,v in entity_map.items() if v['role']=='retron_RT_or_RT_effector_fusion'};rna_ids={k for k,v in entity_map.items() if v['role']=='RNA'};dna_ids={k for k,v in entity_map.items() if v['role']=='DNA'}
  erow={'pdb_id':pdb,'title':title,'method':[x['method'] for x in entry.get('exptl',[])],'resolution_angstrom':entry.get('rcsb_entry_info',{}).get('resolution_combined'),'initial_release_date':entry['rcsb_accession_info']['initial_release_date'],'citation_doi':entry.get('rcsb_primary_citation',{}).get('pdbx_database_id_DOI'),'citation_title':entry.get('rcsb_primary_citation',{}).get('title'),'rt_entity_ids':sorted(rt_ids),'rna_entity_ids':sorted(rna_ids),'dna_entity_ids':sorted(dna_ids),'category':'RT_RNA_DNA_complex_composition' if rt_ids and rna_ids and dna_ids else ('RT_RNA_without_DNA' if rt_ids and rna_ids else ('RT_without_RNA' if rt_ids else 'no_retron_RT')),'coordinate_scope':'deposited_first_model_asymmetric_unit_no_symmetry_expansion','contact_cutoff_angstrom':a.contact_cutoff}
  entries.append(erow)
  if not cif.exists():continue
  with gzip.open(cif,'rt') as handle:d=MMCIF2Dict(handle)
  atom_keys=['label_asym_id','auth_asym_id','label_entity_id','label_seq_id','label_comp_id','label_atom_id','type_symbol','Cartn_x','Cartn_y','Cartn_z','occupancy','pdbx_PDB_model_num','label_alt_id']
  vals=[d['_atom_site.'+key] for key in atom_keys];resolved=defaultdict(set);rnaatoms=[];rtatoms=[];auth={};chain_entity={};backbone=defaultdict(set)
  for i,items in enumerate(zip(*vals)):
   chain,author,eid,seqid,comp,name,element,x,y,z,occ,model,alt=items
   if model!='1' or seqid in ('.','?') or float(occ)<=0:continue
   position=int(seqid);resolved[chain].add(position);auth[chain]=author;chain_entity[chain]=eid
   if name in ('CA',"C4'",'P'):backbone[chain].add(position)
   if element in ('H','D') or alt not in ('.','?','A'):continue
   if eid in rt_ids or eid in rna_ids:
    atom=Atom(str(i),np.array([float(x),float(y),float(z)]),0,float(occ),' ',name,i,element=element)
    atom.xtra={'chain':chain,'entity':eid,'seq_id':position,'residue':comp,'atom':name}
    (rtatoms if eid in rt_ids else rnaatoms).append(atom)
  for chain,positions in resolved.items():
   eid=chain_entity[chain];e=entity_map.get(eid)
   if e is None:continue
   rec={'pdb_id':pdb,'label_asym_id':chain,'auth_asym_id':auth[chain],'entity_id':eid,'role':e['role'],'resolved_residues':len(positions),'deposited_length':e['deposited_length'],'resolved_fraction':len(positions)/e['deposited_length'],'resolved_label_seq_ids':sorted(positions),'backbone_present_label_seq_ids':sorted(backbone[chain])};chains.append(rec);e['resolved_chain_counts'].append({'label_asym_id':chain,'resolved_residues':len(positions)})
  pairs={}
  if rtatoms and rnaatoms:
   search=NeighborSearch(rtatoms)
   for rna in rnaatoms:
    for rt in search.search(rna.coord,a.contact_cutoff,'A'):
     r,p=rt.xtra,rna.xtra;key=(r['chain'],r['seq_id'],p['chain'],p['seq_id']);distance=float(np.linalg.norm(rt.coord-rna.coord))
     if key not in pairs or distance<pairs[key]['minimum_heavy_atom_distance_angstrom']:
      pairs[key]={'pdb_id':pdb,'rt':r,'rna':p,'minimum_heavy_atom_distance_angstrom':distance,'label':'observed_geometric_contact_not_affinity','state':'biological_state_requires_primary_paper_curation'}
  contact_records.extend(pairs.values());erow['RNA_RT_residue_contacts']=len(pairs)
  # Keep deposited covalent/cross-chain link records separately; never infer branch chemistry from distance.
  if '_struct_conn.id' in d:
   keys=[k for k in d if k.startswith('_struct_conn.')]
   for i in range(len(d['_struct_conn.id'])):bonds.append({'pdb_id':pdb,**{k.split('.',1)[1]:d[k][i] for k in keys}})
 for name,rows in [('entries',entries),('entities',entities),('chains',chains),('rna_rt_contacts',contact_records),('deposited_connections',bonds)]:
  (root/(name+'.jsonl')).write_text(''.join(json.dumps(row,sort_keys=True)+'\n' for row in rows))
 for role,name in [('retron_RT_or_RT_effector_fusion','rt_entities'),('RNA','rna_entities')]:
  (root/(name+'.fasta')).write_text(''.join(f">{r['pdb_id']}_{r['entity_id']}\n{r['sequence']}\n" for r in entities if r['role']==role))
 summary={'entries':len(entries),'category_counts':{k:sum(r['category']==k for r in entries) for k in sorted({r['category'] for r in entries})},'unique_RT_sequences':len({r['sequence'] for r in entities if r['role']=='retron_RT_or_RT_effector_fusion'}),'unique_RNA_sequences':len({r['sequence'] for r in entities if r['role']=='RNA'}),'RNA_RT_residue_contacts_across_all_conformers':len(contact_records),'entries_with_RNA_RT_contacts':sum(r.get('RNA_RT_residue_contacts',0)>0 for r in entries),'contact_cutoff_angstrom':a.contact_cutoff,'software':{'biopython':Bio.__version__,'numpy':np.__version__},'limitations':['Conformers and symmetry copies are not independent examples.','Only first model and deposited asymmetric-unit coordinates; no biological-assembly symmetry expansion.','Missing/unresolved residues are not negative contacts.','DNA entities are not RNA and are excluded from RNA contact targets.','No precursor-state identity inferred from an RNA label or a complete deposited sequence.']}
 (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
