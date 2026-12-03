"""Independent mixed protein/RNA geometry and fixed Boltz pseudo-label checks.

These are structural diagnostics, never measurements of binding or activity.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np

AA = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(), 'ARNDCQEGHILKMFPSTWYV'))
RNA = {x:x for x in 'ACGU'}
BACKBONE = {'A': {'N','CA','C','O'}, 'B': {'P',"O5'","C5'","C4'","C3'","O3'","C1'","O4'","C2'","O2'"}}
# Broad diagnostic intervals fixed before model outputs; not force-field energies.
BONDS = {'A': [('N','CA',1.20,1.75),('CA','C',1.25,1.80),('C','O',1.00,1.50)],
         'B': [('P',"O5'",1.35,1.90),("O5'","C5'",1.20,1.70),("C5'","C4'",1.25,1.80),
               ("C4'","C3'",1.25,1.80),("C3'","O3'",1.20,1.70)]}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_atoms(path):
    """Read original coordinates; no atom completion, chain renaming, or gap filling."""
    path=Path(path)
    handle=gzip.open(path,'rt') if path.suffix=='.gz' else path.open()
    with handle:
        if '.cif' in path.suffixes:
            from Bio.PDB.MMCIF2Dict import MMCIF2Dict
            d=MMCIF2Dict(handle)
            fields=('label_asym_id','label_seq_id','label_comp_id','label_atom_id','type_symbol','Cartn_x','Cartn_y','Cartn_z','occupancy','B_iso_or_equiv','pdbx_PDB_model_num','label_alt_id')
            raw=zip(*(d['_atom_site.'+key] for key in fields))
            rows=[{'chain':c,'position':int(p),'residue':r,'atom':a,'element':e,'xyz':[float(x),float(y),float(z)],'occupancy':float(o),'bfactor':float(b),'altloc':alt}
                  for c,p,r,a,e,x,y,z,o,b,model,alt in raw if model=='1' and p not in ('.','?')]
        else:
            rows=[]
            for line in handle:
                if line.startswith('ENDMDL'):break
                if not line.startswith(('ATOM  ','HETATM')):continue
                if line[26].strip():raise ValueError('Insertion codes need an explicit residue mapping')
                rows.append({'chain':line[21],'position':int(line[22:26]),'residue':line[17:20].strip(),
                    'atom':line[12:16].strip(),'element':line[76:78].strip(),
                    'xyz':[float(line[30:38]),float(line[38:46]),float(line[46:54])],
                    'occupancy':float(line[54:60]),'bfactor':float(line[60:66]),'altloc':line[16].strip()})
    atoms={};discarded=[]
    for r in rows:
        key=(r['chain'],r['position'],r['atom'])
        if r['element'] in ('H','D') or r['occupancy']<=0 or r['altloc'] not in ('','A','.','?'):
            discarded.append(key);continue
        if not all(math.isfinite(x) for x in r['xyz']+[r['occupancy']]):raise ValueError('Nonfinite coordinate or occupancy')
        if key in atoms:raise ValueError('Duplicate atom identity after alternate-location policy')
        atoms[key]=r
    if not atoms:raise ValueError('Empty atom table')
    return atoms,discarded


def remap_chains(atoms, protein_chain='A', rna_chain='B', protein_offset=0, rna_offset=0):
    if protein_chain==rna_chain:raise ValueError('Protein and RNA chains must differ')
    known={key[0] for key in atoms}
    if protein_chain not in known or rna_chain not in known:raise ValueError('Explicit chain mapping names an absent chain')
    mapping={protein_chain:('A',protein_offset),rna_chain:('B',rna_offset)}
    result={}
    for (chain,position,atom),row in atoms.items():
        target,offset=mapping.get(chain,('context:'+chain,0))
        new_position=position-offset
        if new_position<1:raise ValueError('Explicit residue offset produces a nonpositive position')
        key=(target,new_position,atom)
        if key in result:raise ValueError('Explicit mapping duplicates an atom')
        result[key]={**row,'source_chain':chain,'source_position':position,'chain':target,'position':new_position}
    # Validate chemistry instead of guessing which chain is protein or RNA.
    for canonical in ('A','B'):sequence_from_residues(chain_residues(result,canonical),canonical)
    return result


def chain_residues(atoms, chain):
    residues=defaultdict(dict)
    for (c,p,a),row in atoms.items():
        if c==chain:residues[p][a]=row
    return dict(residues)


def sequence_from_residues(residues, chain):
    alphabet=AA if chain=='A' else RNA
    sequence=[]
    for position in sorted(residues):
        names={r['residue'] for r in residues[position].values()}
        if len(names)!=1 or next(iter(names)) not in alphabet:raise ValueError('Unsupported/ambiguous residue chemistry; DNA is not RNA')
        sequence.append(alphabet[next(iter(names))])
    return ''.join(sequence)


def interface_pairs(atoms, cutoff=4.5):
    first=[r for key,r in atoms.items() if key[0]=='A'];second=[r for key,r in atoms.items() if key[0]=='B']
    if not first or not second:return set(),0,None
    xyz_b=np.array([r['xyz'] for r in second]);pairs=set();clashes=0;minimum=math.inf
    for start in range(0,len(first),256):
        block=first[start:start+256];xyz_a=np.array([r['xyz'] for r in block]);dist2=np.sum((xyz_a[:,None,:]-xyz_b[None,:,:])**2,axis=-1)
        minimum=min(minimum,float(np.sqrt(dist2.min())))
        clashes+=int((dist2<1.5**2).sum())
        for i,j in zip(*np.where(dist2<=cutoff**2)):pairs.add((block[i]['position'],second[j]['position']))
    return pairs,clashes,minimum


def chain_geometry(atoms, chain, expected_sequence=None):
    residues=chain_residues(atoms,chain)
    if not residues:raise ValueError('Missing canonical protein/RNA chain')
    sequence=sequence_from_residues(residues,chain);positions=sorted(residues)
    missing=[{'position':p,'atoms':sorted(BACKBONE[chain]-set(r))} for p,r in residues.items() if BACKBONE[chain]-set(r)]
    bonds=[]
    for p,r in residues.items():
        for x,y,low,high in BONDS[chain]:
            if x in r and y in r:
                length=float(np.linalg.norm(np.array(r[x]['xyz'])-r[y]['xyz']));bonds.append((length,low,high))
        x,y,low,high=('C','N',1.10,1.60) if chain=='A' else ("O3'",'P',1.35,1.90)
        if p+1 in residues and x in r and y in residues[p+1]:
            length=float(np.linalg.norm(np.array(r[x]['xyz'])-residues[p+1][y]['xyz']));bonds.append((length,low,high))
    return {'sequence':sequence,'sequence_sha256':hashlib.sha256(sequence.encode()).hexdigest(),
        'residues':len(residues),'positions':positions,'contiguous_from_one':positions==list(range(1,len(positions)+1)),
        'exact_expected_sequence':None if expected_sequence is None else sequence==expected_sequence,
        'missing_required_backbone_atoms':missing,'checked_backbone_bonds':len(bonds),
        'backbone_bond_outliers':sum(not low<=length<=high for length,low,high in bonds),
        'backbone_bond_ranges_angstrom':BONDS[chain]}


def geometry_report(atoms, expected=None):
    report={'chains':{},'interpretation':'geometry_only_not_binding_or_activity','interchain_clash_cutoff_angstrom':1.5}
    for chain in ('A','B'):
        report['chains'][chain]=chain_geometry(atoms,chain,None if expected is None else expected[chain])
    pairs,clashes,minimum=interface_pairs(atoms)
    report.update(RNA_RT_distinct_residue_contacts_4p5A=len(pairs),interchain_heavy_atom_pairs_below_1p5A=clashes,
                  minimum_interchain_heavy_atom_distance_angstrom=minimum,
                  other_chains=sorted({r['chain'] for r in atoms.values()}-{'A','B'}))
    return report


def kabsch(mobile,target,weights=None):
    mobile,target=np.asarray(mobile,dtype=float),np.asarray(target,dtype=float)
    if mobile.shape!=target.shape or mobile.ndim!=2 or mobile.shape[1]!=3 or len(mobile)<3:raise ValueError('Need aligned point arrays with >=3 coordinates')
    if not np.isfinite(mobile).all() or not np.isfinite(target).all():raise ValueError('Nonfinite alignment coordinates')
    w=np.ones(len(mobile)) if weights is None else np.asarray(weights,dtype=float)
    if w.shape!=(len(mobile),) or np.any(w<=0):raise ValueError('Invalid alignment weights')
    w=w/w.sum();cm=(mobile*w[:,None]).sum(0);ct=(target*w[:,None]).sum(0)
    u,_,vt=np.linalg.svd(((mobile-cm)*w[:,None]).T@(target-ct));correction=np.eye(3);correction[-1,-1]=np.linalg.det(u@vt)
    rotation=u@correction@vt;translation=ct-cm@rotation
    return rotation,translation


def compare_complex(atoms, reference):
    """Same-position correspondence only; reference gaps remain masked unknowns."""
    keys={chain:sorted(k for k in reference if k in atoms and k[0]==chain and k[2]==('CA' if chain=='A' else "C4'")) for chain in ('A','B')}
    available={chain:sorted(k for k in reference if k[0]==chain and k[2]==('CA' if chain=='A' else "C4'")) for chain in ('A','B')}
    coverage={chain:{'reference_available_anchors':len(available[chain]),'mapped_anchors':len(keys[chain]),'mapped_fraction':len(keys[chain])/len(available[chain]) if available[chain] else None,'missing_prediction_anchor_positions':[k[1] for k in available[chain] if k not in atoms]} for chain in ('A','B')}
    complete=all(available[c] and len(keys[c])==len(available[c]) for c in ('A','B'))
    if min(map(len,keys.values()))<3:return {'reference_coverage':coverage,'primary_accuracy_eligible':False,'metric_scope':'insufficient_mapped_anchors','reason':'Fewer than three mapped anchors per polymer'}
    ordered=keys['A']+keys['B'];mobile=np.array([atoms[k]['xyz'] for k in ordered]);target=np.array([reference[k]['xyz'] for k in ordered]);weights=[.5/len(keys[k[0]]) for k in ordered]
    rotation,translation=kabsch(mobile,target,weights);aligned=mobile@rotation+translation
    result={'reference_coverage':coverage,'primary_accuracy_eligible':complete,'metric_scope':'complete_observed_anchor_coverage' if complete else 'partial_alignment_not_primary_accuracy','fit':'one proper rigid transform, equal total weight per polymer; proteinCA andRNA C4prime anchors','mapped_anchors':{c:len(k) for c,k in keys.items()},'chain_rmsd_angstrom':{}}
    start=0
    for chain in ('A','B'):
        n=len(keys[chain]);result['chain_rmsd_angstrom'][chain]=float(np.sqrt(np.mean(np.sum((aligned[start:start+n]-target[start:start+n])**2,axis=1))));start+=n
    n=len(keys['A']);pr,pt=kabsch(mobile[:n],target[:n]);result['RNA_C4prime_RMSD_after_protein_only_fit_angstrom']=float(np.sqrt(np.mean(np.sum((mobile[n:]@pr+pt-target[n:])**2,axis=1))))
    # Same observed atom-name mask on both sides avoids inventing missing experimental atoms.
    common=set(reference)&set(atoms);ref_contacts,_,_=interface_pairs({k:reference[k] for k in common});pred_contacts,_,_=interface_pairs({k:atoms[k] for k in common})
    result['observed_atom_mask_contact_comparison']={'native_contacts':len(ref_contacts),'prediction_contacts':len(pred_contacts),'shared_contacts':len(ref_contacts&pred_contacts),'recall':len(ref_contacts&pred_contacts)/len(ref_contacts) if ref_contacts else None,'precision':len(ref_contacts&pred_contacts)/len(pred_contacts) if pred_contacts else None,'scope':'same mapped observed heavy atoms only; unknown residues/atoms excluded'}
    return result


def boltz_gate(atoms, confidence, expected, policy):
    report=geometry_report(atoms,expected);reasons=[];means={}
    for chain,threshold in [('A',policy['protein_residue_mean_plddt_minimum']),('B',policy['rna_residue_mean_plddt_minimum'])]:
        c=report['chains'][chain]
        if not c['exact_expected_sequence'] or not c['contiguous_from_one']:reasons.append(chain+':sequence_or_positions_mismatch')
        if c['missing_required_backbone_atoms']:reasons.append(chain+':missing_required_backbone')
        vals=[]
        for residue in chain_residues(atoms,chain).values():
            b=np.array([x['bfactor'] for x in residue.values()])
            if not np.isfinite(b).all() or np.any(b<0) or np.any(b>100) or np.ptp(b)>0.0011:raise ValueError('Invalid/nonuniform per-residue Boltz pLDDT B factors')
            vals.append(float(np.mean(b))/100.)
        means[chain]=float(np.mean(vals))
        if means[chain]<threshold:reasons.append(chain+':low_mean_plddt')
    pair=confidence['pair_chains_iptm'];scores=[float(pair['0']['1']),float(pair['1']['0'])]
    if any(not math.isfinite(x) or not 0<=x<=1 for x in scores):raise ValueError('Invalid protein-RNA pair ipTM')
    if min(scores)<policy['protein_rna_pair_iptm_minimum']:reasons.append('low_bidirectional_pair_iptm')
    if report['RNA_RT_distinct_residue_contacts_4p5A']<policy['minimum_distinct_protein_RNA_residue_contact_pairs']:reasons.append('too_few_residue_contacts')
    if report['interchain_heavy_atom_pairs_below_1p5A']>policy['maximum_interchain_heavy_atom_pairs_below_1p5A']:reasons.append('severe_interchain_clashes')
    if report['other_chains']:reasons.append('unexpected_other_chains_for_binary_gate')
    return {'joint_quality_pass':not reasons,'failure_reasons':reasons,'residue_mean_plddt':means,'directed_pair_iptm':scores,'geometry':report,'meaning':'heuristic_pseudolabel_quality_not_experimental_interface_accuracy'}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--structure',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--reference-observed-atoms',type=Path);p.add_argument('--protein-chain',default='A');p.add_argument('--rna-chain',default='B');p.add_argument('--protein-residue-offset',type=int,default=0);p.add_argument('--rna-residue-offset',type=int,default=0);p.add_argument('--boltz-confidence',type=Path);p.add_argument('--expected-input',type=Path);p.add_argument('--policy',type=Path,default=Path('configs/joint_codesign/boltz_quality_filter_v1.json'));a=p.parse_args(argv)
    if a.output.exists():raise ValueError('Output must be new')
    result={'input_structure_sha256':sha(a.structure),'status':'invalid_or_unassessable'}
    try:
        atoms,discarded=read_atoms(a.structure);result['discarded_atoms']=discarded
        atoms=remap_chains(atoms,a.protein_chain,a.rna_chain,a.protein_residue_offset,a.rna_residue_offset)
        result['explicit_input_mapping']={'protein_chain':a.protein_chain,'rna_chain':a.rna_chain,'protein_residue_offset_subtracted':a.protein_residue_offset,'rna_residue_offset_subtracted':a.rna_residue_offset}
        expected=None
        if a.expected_input:
            payload=json.loads(a.expected_input.read_text());expected={'A':payload['sequences'][0]['protein']['sequence'],'B':payload['sequences'][1]['rna']['sequence']}
            result['expected_input_sha256']=sha(a.expected_input)
        if a.boltz_confidence:
            if not a.expected_input:raise ValueError('Boltz gate requires original input')
            result['quality_gate']=boltz_gate(atoms,json.loads(a.boltz_confidence.read_text()),expected,json.loads(a.policy.read_text()));result['policy_sha256']=sha(a.policy);result['confidence_sha256']=sha(a.boltz_confidence);result['expected_input_sha256']=sha(a.expected_input)
        else:result['geometry']=geometry_report(atoms,expected)
        if a.reference_observed_atoms:
            reference={}
            for row in map(json.loads,a.reference_observed_atoms.read_text().splitlines()):
                key=(row['canonical_chain'],row['full_deposited_sequence_position'],row['atom_name']);reference[key]={'chain':key[0],'position':key[1],'atom':key[2],**row}
            comparison=compare_complex(atoms,reference)
            observed=geometry_report(atoms,expected)
            exact_sequence=expected is not None and all(c['exact_expected_sequence'] and c['contiguous_from_one'] for c in observed['chains'].values())
            comparison['exact_full_native_input_sequence_verified']=exact_sequence
            comparison['primary_accuracy_eligible']=comparison['primary_accuracy_eligible'] and exact_sequence
            if not exact_sequence:comparison['primary_accuracy_exclusion']='Missing or mismatched full native input sequence check'
            result['reference_comparison']=comparison;result['reference_sha256']=sha(a.reference_observed_atoms)
        result['status']='assessed'
    except (ValueError,KeyError) as error:result['error']=str(error)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'status':result['status'],'output':str(a.output)}))

if __name__=='__main__':main()
