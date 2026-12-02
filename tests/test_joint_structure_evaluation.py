import copy
import json
from pathlib import Path
import numpy as np
import pytest
from retro_gan.evaluation.joint_structure import BACKBONE, boltz_gate, compare_complex, geometry_report, kabsch, sequence_from_residues


def atoms():
    result={}
    for chain,n in [('A',5),('B',3)]:
        for pos in range(1,n+1):
            # Noncollinear anchors; finite simple geometry, not a physically valid complex fixture.
            for atom in BACKBONE[chain]:
                result[chain,pos,atom]={'chain':chain,'position':pos,'atom':atom,'residue':'ALA' if chain=='A' else 'A','element':atom[0],'xyz':[pos*.3,(pos%2)*.4,0. if chain=='A' else 2.], 'occupancy':1.,'bfactor':80.,'altloc':''}
    return result


def test_one_transform_recovers_rigid_motion_but_retains_interface_error():
    ref=atoms();moving=copy.deepcopy(ref)
    rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    for row in moving.values():row['xyz']=(np.array(row['xyz'])@rotation+[12.,5.,-3.]).tolist()
    same=compare_complex(moving,ref)
    assert max(same['chain_rmsd_angstrom'].values())<1e-12
    for key,row in moving.items():
        if key[0]=='B':row['xyz'][2]+=10
    different=compare_complex(moving,ref)
    assert different['RNA_C4prime_RMSD_after_protein_only_fit_angstrom']>9.9
    assert different['chain_rmsd_angstrom']['B']>1


def test_quality_gate_requires_each_direction_and_exact_sequences():
    fixture=atoms();policy=json.loads(Path('configs/joint_codesign/boltz_quality_filter_v1.json').read_text());conf={'pair_chains_iptm':{'0':{'1':.8},'1':{'0':.7}}}
    good=boltz_gate(fixture,conf,{'A':'AAAAA','B':'AAA'},policy)
    assert good['joint_quality_pass']
    conf['pair_chains_iptm']['1']['0']=.59
    bad=boltz_gate(fixture,conf,{'A':'AAAAA','B':'AAA'},policy)
    assert 'low_bidirectional_pair_iptm' in bad['failure_reasons']
    bad=boltz_gate(fixture,conf,{'A':'AAAAG','B':'AAA'},policy)
    assert 'A:sequence_or_positions_mismatch' in bad['failure_reasons']
    conf['pair_chains_iptm']['1']['0']=float('nan')
    with pytest.raises(ValueError,match='Invalid'):boltz_gate(fixture,conf,{'A':'AAAAA','B':'AAA'},policy)


def test_plddt_is_residue_weighted_and_dna_rejected():
    fixture=atoms();fixture['A',1,'CB']={**fixture['A',1,'CA'],'atom':'CB'}
    for key,row in fixture.items():
        if key[0]=='A' and key[1]==1:row['bfactor']=50.
    policy=json.loads(Path('configs/joint_codesign/boltz_quality_filter_v1.json').read_text());conf={'pair_chains_iptm':{'0':{'1':.8},'1':{'0':.8}}}
    report=boltz_gate(fixture,conf,{'A':'AAAAA','B':'AAA'},policy)
    assert report['residue_mean_plddt']['A']==pytest.approx(.74)
    with pytest.raises(ValueError,match='DNA is not RNA'):
        sequence_from_residues({1:{'P':{'residue':'DA'}}},'B')


def test_missing_atoms_positions_and_nonfinite_alignment_are_not_silent():
    fixture=atoms();del fixture['B',2,'P']
    report=geometry_report(fixture)
    assert report['chains']['B']['missing_required_backbone_atoms']==[{'position':2,'atoms':['P']}]
    with pytest.raises(ValueError,match='Nonfinite'):
        kabsch([[0,0,0],[1,0,0],[0,float('nan'),1]],np.zeros((3,3)))


def test_explicit_polymer_chain_and_global_number_offsets():
    from retro_gan.evaluation.joint_structure import remap_chains
    ref=atoms();swapped={}
    for (chain,pos,atom),row in ref.items():
        source='X' if chain=='A' else 'Y';offset=0 if chain=='A' else 100
        swapped[source,pos+offset,atom]={**row,'chain':source,'position':pos+offset}
    result=remap_chains(swapped,'X','Y',0,100)
    assert set(result)==set(ref)
    with pytest.raises(ValueError,match='absent'):remap_chains(swapped)
    with pytest.raises(ValueError,match='Unsupported'):remap_chains(swapped,'Y','X')


def test_truncation_reports_reference_coverage_and_cannot_pass_primary_accuracy():
    ref=atoms();truncated={key:row for key,row in ref.items() if key[:2]!=('A',5)}
    report=compare_complex(truncated,ref)
    assert not report['primary_accuracy_eligible']
    assert report['reference_coverage']['A']['mapped_fraction']==.8
    assert report['reference_coverage']['A']['missing_prediction_anchor_positions']==[5]
    assert report['metric_scope']=='partial_alignment_not_primary_accuracy'


def test_severe_interchain_clash_rejects_pseudolabel():
    fixture=atoms()
    for key,row in fixture.items():
        if key[0]=='B':row['xyz'][2]=.1
    policy=json.loads(Path('configs/joint_codesign/boltz_quality_filter_v1.json').read_text());conf={'pair_chains_iptm':{'0':{'1':.8},'1':{'0':.8}}}
    report=boltz_gate(fixture,conf,{'A':'AAAAA','B':'AAA'},policy)
    assert not report['joint_quality_pass'] and 'severe_interchain_clashes' in report['failure_reasons']
