#!/usr/bin/env python3
"""Freeze experimental structural-transfer cases before prediction/model outcomes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

CASES=(('Ec83_development','9E8Z','C','E','development'),
       ('Eco1_Ec86','7XJG','A','D','structural_transfer'),
       ('Eco2_Ec67','9LM3','A','E','structural_transfer'),
       ('Eco7_Ec78','9KJX','A','H','structural_transfer'),
       ('Eco8','9P4J','E','I','structural_transfer'),
       ('ATPase_associated_IA','9N69','E','H','structural_transfer'),
       ('Kva2_IX','36HT','A','D','structural_transfer'))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('data/structure_reference'));p.add_argument('--output',type=Path,default=Path('data/structure_reference/transfer_panel_v1'));a=p.parse_args()
 if a.output.exists():raise ValueError('Output must be new')
 es={(e['pdb_id'],c):e for e in map(json.loads,(a.root/'entities.jsonl').read_text().splitlines()) for c in e['label_asym_ids']}
 hits=list(map(json.loads,(a.root/'overlap/qualifying_hits.jsonl').read_text().splitlines()))
 selected=json.loads((a.root/'boltz_panel_v1/manifest.json').read_text());train={x['pair_id'] for x in selected['cases'] if x['split']=='train'}
 groups=json.loads((a.root/'overlap/combined_structure_groups.json').read_text())['groups']
 a.output.mkdir(parents=True);records=[]
 for name,pdb,protein,rna,role in CASES:
  group=next(g for g in groups if pdb in g);overlap=[h for h in hits if h['structure_entity'].split('_')[0] in group]
  training_overlap=sorted({h['pair_id'] for h in overlap if h['pair_id'] in train})
  if training_overlap:raise ValueError('Selected experimental system overlaps actual adaptation panel')
  out=a.output/name;out.mkdir();entry=json.loads((a.root/'metadata'/(pdb+'.json')).read_text());source=a.root/'coordinates'/(pdb+'.cif.gz')
  with gzip.open(source,'rt') as handle:d=MMCIF2Dict(handle)
  mapping={protein:'A',rna:'B'};atoms=[]
  fields=['label_asym_id','label_seq_id','label_comp_id','label_atom_id','type_symbol','Cartn_x','Cartn_y','Cartn_z','occupancy','pdbx_PDB_model_num','label_alt_id']
  for chain,pos,residue,atom,element,x,y,z,occupancy,model,alt in zip(*(d['_atom_site.'+k] for k in fields)):
   if chain in mapping and model=='1' and pos not in ('.','?') and float(occupancy)>0 and alt in ('.','?','A') and element not in ('H','D'):
    atoms.append({'canonical_chain':mapping[chain],'full_deposited_sequence_position':int(pos),'source_label_chain':chain,'residue_name':residue,'atom_name':atom,'element':element,'xyz':[float(x),float(y),float(z)],'occupancy':float(occupancy)})
  (out/'observed_target_atoms.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in atoms))
  seqa,seqb=es[pdb,protein]['sequence'],es[pdb,rna]['sequence']
  payload={'version':1,'sequences':[{'protein':{'id':'A','sequence':seqa,'msa':'empty'}},{'rna':{'id':'B','sequence':seqb}}]}
  (out/'native_binary.yaml').write_text(json.dumps(payload,indent=2)+'\n')
  chains=[]
  for original,canonical in mapping.items():
   entity=es[pdb,original];positions=sorted({r['full_deposited_sequence_position'] for r in atoms if r['canonical_chain']==canonical})
   chains.append({'canonical_chain':canonical,'original_label_chain':original,'entity_id':entity['entity_id'],'deposited_sequence':entity['sequence'],'deposited_sequence_sha256':entity['sequence_sha256'],'deposited_length':entity['deposited_length'],'observed_residue_positions':positions,'unobserved_residue_positions':[i for i in range(1,entity['deposited_length']+1) if i not in positions],'mutation_description':entity['mutation_description'],'polymer_type':entity['polymer_type']})
  records.append({'case_id':name,'role':role,'pdb_id':pdb,'group_pdb_ids':group,'source_coordinate_path':str(source),'source_coordinate_sha256':sha(source),'source_url':f'https://files.rcsb.org/download/{pdb}.cif.gz','citation_doi':entry.get('rcsb_primary_citation',{}).get('pdbx_database_id_DOI'),'initial_release_date':entry['rcsb_accession_info']['initial_release_date'],'after_paper_Dec2024_deposition_cutoff':entry['rcsb_accession_info']['deposit_date'][:10]>'2024-12-31','deposition_date':entry['rcsb_accession_info']['deposit_date'],'foundation_checkpoint1190_exclusion_confirmed':False,'foundation_overlap_caveat':'Paper cutoff alone does not audit checkpoint distillation/pretraining or homologous templates.','prior_180_exposed_overlap_pair_ids':sorted({h['pair_id'] for h in overlap if h['benchmark_role']=='prior_development'}),'selected33training_overlap_pair_ids':training_overlap,'chains':chains,'files':{p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in out.iterdir()},'target_scope':'only observed positive-occupancy heavy atoms; no coordinates imputed for gaps','prediction_input_scope':'full deposited construct sequences, including unresolved residues and any construct tags','native_context':'RNA and DNA present in original experimental assembly; omitted product DNA/effectors can affect binary prediction','context_control':'Optional separately labeled native RNA+RT+DNA control; no quality-threshold tuning on transfer cases','generation_benchmark':'If native structure supplied to generator, label template-conditioned redesign and score same-input controls; never call it withheld-coordinate prediction.'})
 manifest={'status':'frozen_before_joint_prediction_outcomes','cases':records,'n_development':1,'n_structural_transfer_groups':6,'selected_adaptation_panel_sha256':sha(a.root/'boltz_panel_v1/manifest.json'),'homology_groups_sha256':sha(a.root/'overlap/combined_structure_groups.json'),'overlap_edges_sha256':sha(a.root/'overlap/qualifying_hits.jsonl'),'license':'CC0-1.0','protocol':'No experimental case used for adaptation. Ec83development only. Structural-transfer systems are not asserted unseen sequences or foundation-independent. Compare experimental coordinates only through mapped observation masks; preserve failed outputs. Paired model comparisons use identical conditions.'}
 (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'output':str(a.output),'cases':len(records),'transfer_groups':6,'manifest_sha256':sha(a.output/'manifest.json')},indent=2))

if __name__=='__main__':main()
