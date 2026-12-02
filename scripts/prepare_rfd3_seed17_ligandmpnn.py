#!/usr/bin/env python3
"""Prepare the predeclared RFD3 protein-redesign parent without sampling."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

PLAN_SHA = '45cbe50a7ce1355ac27b0658041c85310af7859485f3ab7f3dbc4099e4f6a812'
PARENT_ID = 'length_a3466609b01fd31f:rfd3na_unchanged:joint:17'
ATTEMPT_ID = 'length_a3466609b01fd31f:rfd3na_ligandmpnn:joint:17'
ORIGINAL_PREFIX = '/ibex/project/c2014/retro-gan/'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ref(path):return {'path': str(path), 'sha256': sha(path)}


def portable_parent(original):
    """Relocate only known artifact paths; preserve all scientific identity fields."""
    result = copy.deepcopy(original); changes = {}
    for key in ('structure_path', 'execution_receipt_path', 'dispatch_receipt_path'):
        old = original[key]
        if not old.startswith(ORIGINAL_PREFIX):raise ValueError('Unknown original host path; no guessed relocation')
        new = old[len(ORIGINAL_PREFIX):]
        if Path(new).is_absolute() or '..' in Path(new).parts:raise ValueError('Unsafe relative artifact path')
        result[key] = new; changes[key] = {'original': old, 'portable': new}
    return result, changes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=Path('outputs/matched-joint-final-plan-v1/planned_attempts.json'))
    p.add_argument('--parent-records', type=Path, default=Path('outputs/matched-joint-draws-v1/36c0d60da698222eae24d665/output_records.jsonl'))
    p.add_argument('--output', type=Path, default=Path('data/structure_reference/ligandmpnn_rfd3_seed17_v1'))
    a = p.parse_args()
    if a.output.exists():raise ValueError('Output must be new')
    if sha(a.plan) != PLAN_SHA:raise ValueError('Final matched plan changed')
    plan = json.loads(a.plan.read_text())
    downstream = next(r for r in plan['attempts'] if r['design_id'] == ATTEMPT_ID)
    expected = next(r for r in plan['attempts'] if r['design_id'] == PARENT_ID)
    if downstream['parent_attempt_id'] != PARENT_ID or downstream['redesign_seed'] != 17 or downstream['mode'] != 'joint_redesign':
        raise ValueError('Not the one predeclared joint-context redesign')
    records = [json.loads(line) for line in a.parent_records.read_text().splitlines()]
    matches = [r for r in records if r['design_id'] == PARENT_ID]
    if len(matches) != 1:raise ValueError('Original registered parent must be unique')
    original = matches[0]; parent, changes = portable_parent(original)
    if not parent['valid'] or parent['reused_registered_pilot'] is not True:raise ValueError('Original full-size pilot not successfully registered')
    for pathkey, hashkey in [('structure_path', 'structure_sha256'), ('execution_receipt_path', 'execution_receipt_sha256'), ('dispatch_receipt_path', 'dispatch_receipt_sha256')]:
        if sha(parent[pathkey]) != parent[hashkey]:raise ValueError('Relocated original artifact changed')
    from retro_gan.models import joint_ligandmpnn as stage
    from retro_gan.evaluation.joint_structure import geometry_report, remap_chains
    stage.validate_parent_identity(parent, expected, PLAN_SHA, plan['protocol']['rfd3na_sampling']['steps'])
    atoms = stage.structure_atoms(parent, False)
    native_atoms, removed = stage.scaffold_atoms(atoms, parent, native_input=True)
    a.output.mkdir(parents=True)
    preview = a.output / 'native_input_preview.pdb'; stage.write_exact_pdb(native_atoms, preview)
    record_path = a.output / 'parent_record.jsonl'; record_path.write_text(json.dumps(parent, sort_keys=True) + '\n')
    relocation = {'source_record_file': ref(a.parent_records), 'source_record_canonical_sha256': stage.record_sha(original),
        'derived_record': ref(record_path), 'derived_record_canonical_sha256': stage.record_sha(parent),
        'only_changed_fields': changes, 'all_other_fields_identical': True,
        'meaning': 'Host-relative artifact relocation only; original records and receipt bytes remain unchanged.'}
    relocation_path = a.output / 'parent_record_relocation.json'; relocation_path.write_text(json.dumps(relocation, indent=2) + '\n')
    geometry = geometry_report(remap_chains(atoms, parent['protein_chain'], parent['rna_chain'], parent['protein_residue_offset'], parent['rna_residue_offset']))
    monomer = next(r for r in plan['monomer_attempts'] if r['design_id'] == 'length_a3466609b01fd31f:rfd3na_ligandmpnn:independent:protein')
    manifest = {'status': 'input_and_exact_PDB_representability_verified_no_sampling', 'attempt': downstream,
        'plan': ref(a.plan), 'registered_parent_source': ref(a.parent_records), 'portable_parent': ref(record_path),
        'relocation': ref(relocation_path), 'native_input_preview': ref(preview),
        'source_structure': {'path': parent['structure_path'], 'sha256': parent['structure_sha256']},
        'source_execution': {'path': parent['execution_receipt_path'], 'sha256': parent['execution_receipt_sha256']},
        'native_chains': {'protein': parent['protein_chain'], 'RNA': parent['rna_chain']},
        'lengths': {'protein': parent['rt_length'], 'RNA': parent['rna_length']},
        'RNA_atoms_preserved': sum(key[0] == parent['rna_chain'] for key in native_atoms),
        'protein_backbone_atoms_preserved': sum(key[0] == parent['protein_chain'] for key in native_atoms),
        'original_protein_sidechain_atoms_removed': len(removed), 'no_coordinate_rounding': True,
        'source_RNA_bond_outliers_preserved': geometry['chains']['B']['backbone_bond_outliers'],
        'stage_policy': stage.LIGANDMPNN_STAGE_POLICY, 'joint_atomic_context': 1,
        'protein_only_control': {'attempt_id': monomer['design_id'], 'parent_attempt_id': monomer['parent_attempt_id'],
            'status': 'pending_actual_independent_RFD3_protein_draw', 'joint_backbone_substitution_forbidden': True},
        'new_sequences_sampled': 0, 'preparer': ref(Path(__file__)),
        'scope': 'Original RFD3 generation followed by one fixed protein redesign; unchanged RNA/backbone, no binding claim.'}
    path = a.output / 'manifest.json'; path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'manifest': ref(path), 'RNA_atoms_preserved': manifest['RNA_atoms_preserved'], 'RNA_bond_outliers': manifest['source_RNA_bond_outliers_preserved']}))


if __name__ == '__main__':main()
