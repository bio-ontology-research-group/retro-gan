"""RF3 evaluation input isolation and sequence roundtrip checks."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

path=Path(__file__).resolve().parents[1]/'scripts/run_rf3_evaluator.py'
spec=importlib.util.spec_from_file_location('rf3_evaluator',path)
rf3=importlib.util.module_from_spec(spec);spec.loader.exec_module(rf3)


def test_sequence_conversion_has_no_reference_or_msa(tmp_path):
    path=tmp_path/'input.yaml'
    x={'version':1,'sequences':[{'protein':{'id':'A','sequence':'ACD','msa':'empty'}},{'rna':{'id':'B','sequence':'ACGU'}}]}
    path.write_text(json.dumps(x));result=rf3.sequence_input(path,'native_case')
    assert result=={'name':'native_case','components':[{'seq':'ACD','chain_id':'A'},{'seq':'ACGU','chain_id':'B','chain_type':'POLYRIBONUCLEOTIDE'}]}
    x['templates']=[];path.write_text(json.dumps(x))
    with pytest.raises(ValueError):rf3.sequence_input(path,'native_case')


def test_native_parser_roundtrip_and_conditioning_checks():
    class Array:
        chain_id=['A','A','A','B','B','B'];res_id=[1,1,2,1,2,2];res_name=['ALA','ALA','CYS','A','U','U']
        def __len__(self):return 6
    native=SimpleNamespace(atom_array=Array(),chain_info={'A':{},'B':{}},template_selection=None,ground_truth_conformer_selection=None)
    expected={'components':[{'chain_id':'A','seq':'AC'},{'chain_id':'B','seq':'AU'}]}
    assert rf3.audit_native_input(native,expected)['atom_count']==6
    native.chain_info['A']['msa_path']='foreign.a3m'
    with pytest.raises(ValueError,match='MSA'):rf3.audit_native_input(native,expected)
    native.chain_info['A']={};native.template_selection='A'
    with pytest.raises(ValueError,match='structural conditioning'):rf3.audit_native_input(native,expected)
    native.template_selection=None;expected['components'][1]['seq']='AT'
    with pytest.raises(ValueError,match='sequence mismatch'):rf3.audit_native_input(native,expected)


def test_native_parser_missing_or_renumbered_residues_rejected():
    class Array:
        chain_id=['A','B'];res_id=[2,1];res_name=['ALA','A']
        def __len__(self):return 2
    native=SimpleNamespace(atom_array=Array(),chain_info={},template_selection=None,ground_truth_conformer_selection=None)
    with pytest.raises(ValueError,match='numbering'):
        rf3.audit_native_input(native,{'components':[{'chain_id':'A','seq':'A'},{'chain_id':'B','seq':'A'}]})


def test_experimental_accuracy_requires_frozen_native_case(tmp_path,monkeypatch):
    original=tmp_path/'native.yaml';observed=tmp_path/'atoms.jsonl';panel=tmp_path/'panel.json'
    original.write_text(json.dumps({'version':1,'sequences':[{'protein':{'id':'A','sequence':'ACD','msa':'empty'}},{'rna':{'id':'B','sequence':'AU'}}]}))
    observed.write_text('{}\n')
    row={'case_id':'native','pdb_id':'TEST','role':'transfer','target_scope':'observed_only','native_context':'DNA omitted','chains':[{'canonical_chain':'A','deposited_sequence':'ACD'},{'canonical_chain':'B','deposited_sequence':'AU'}],'files':{'native_binary.yaml':{'sha256':rf3.sha(original)},'observed_target_atoms.jsonl':{'sha256':rf3.sha(observed)}}}
    panel.write_text(json.dumps({'cases':[row]}));monkeypatch.setattr(rf3,'NATIVE_PANEL_SHA',rf3.sha(panel))
    assert rf3.observed_reference_binding(panel,'native',original,observed)['pdb_id']=='TEST'
    changed=json.loads(original.read_text());changed['sequences'][0]['protein']['sequence']='AAA'
    path=tmp_path/'same_lengths.yaml';path.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='full native sequences'):rf3.observed_reference_binding(panel,'native',path,observed)
    with pytest.raises(ValueError,match='requires'):rf3.observed_reference_binding(None,None,original,observed)
    observed.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='target hash'):rf3.observed_reference_binding(panel,'native',original,observed)
    panel.write_text('{"cases":[]}')
    with pytest.raises(ValueError,match='frozen'):rf3.observed_reference_binding(panel,'native',original,observed)
