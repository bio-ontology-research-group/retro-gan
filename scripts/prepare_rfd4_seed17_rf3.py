#!/usr/bin/env python3
"""Bind the predeclared full-size RFD4 seed17 sample to sequence-only RF3 input."""
import argparse
import hashlib
import json
from pathlib import Path

DESIGN_ID = 'length_a3466609b01fd31f:rfd4_unchanged:joint:17'
PLAN_SHA = '45cbe50a7ce1355ac27b0658041c85310af7859485f3ab7f3dbc4099e4f6a812'
EARLIER_PLAN_SHA = '5f9b4d9b3e5ddaaa150937d3fc7e68aaf1f36f1d71f708030bc6f1286dd3124d'
STRUCTURE_SHA = '21507939a5e160ae0b4609863c14af3e7c4e0fe24f35129d944ef98425f0b149'
EXECUTION_SHA = '21b96f934157f8e3067b5b2001d6ece93160bc6a954fdc74dcbd4eb75332a838'
SETTINGS_SHA = '90d7d007ea22f30113774029e47639ed943ea2bc7aa8ff06592beab4fca6e32a'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ref(path):return {'path': str(path), 'sha256': sha(path)}


def selected_attempt(plan):
    rows = [r for r in plan['attempts'] if r['design_id'] == DESIGN_ID]
    if len(rows) != 1 or plan['fixed_refolding_attempt_count'] != 104:
        raise ValueError('Wrong predeclared refolding panel')
    row = rows[0]
    if row.get('independent_refolding_selected') is not True or row['seed'] != 17 or row['rt_length'] != 585 or row['rna_length'] != 129:
        raise ValueError('Original seed17 sample is not the fixed refolding case')
    return row


def sequence_payload(geometry, verified_chains):
    expected = {'A': ('protein', 585, set('ACDEFGHIKLMNPQRSTVWY')), 'B': ('rna', 129, set('ACGU'))}
    verified = {r['chain']: r for r in verified_chains}
    if set(geometry['chains']) != set(expected) or set(verified) != set(expected):
        raise ValueError('Unexpected generated chain scope')
    sequences = {}
    for chain, (polymer, length, alphabet) in expected.items():
        row = geometry['chains'][chain]; v = verified[chain]; seq = row['sequence']
        if (len(seq) != length or set(seq) - alphabet or not row['contiguous_from_one']
                or seq != v['sequence'] or v['polymer'] != polymer or v['residue_offset'] != 0
                or hashlib.sha256(seq.encode()).hexdigest() != v['sequence_sha256']):
            raise ValueError('Generated sequence/chain mapping differs from verified CIF')
        sequences[chain] = seq
    # Bond/clash defects are retained diagnostics, never a reason to substitute a draw.
    return {'version': 1, 'sequences': [{'protein': {'id': 'A', 'sequence': sequences['A'], 'msa': 'empty'}},
                                      {'rna': {'id': 'B', 'sequence': sequences['B']}}]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--design-root', type=Path, default=Path('outputs/joint-rfd4-full-56953435/design'))
    p.add_argument('--plan', type=Path, default=Path('outputs/matched-joint-final-plan-v1/planned_attempts.json'))
    p.add_argument('--output', type=Path, default=Path('data/structure_reference/rf3_rfd4_seed17_final_v1'))
    a = p.parse_args()
    if a.output.exists():raise ValueError('Output must be new; no silent input replacement')
    if sha(a.plan) != PLAN_SHA:raise ValueError('Predeclared attempt plan changed')
    plan = json.loads(a.plan.read_text()); row = selected_attempt(plan)
    earlier_path = Path('outputs/matched-joint-dispatch-rfd4-ready-v1/planned_attempts.json')
    if sha(earlier_path) != EARLIER_PLAN_SHA:raise ValueError('Earlier predeclared selection changed')
    earlier = json.loads(earlier_path.read_text())
    selected = lambda p: {r['design_id'] for r in p['attempts'] if r.get('independent_refolding_selected') is True}
    if len(selected(plan)) != 104 or selected(plan) != selected(earlier):raise ValueError('Refold membership changed after resource update')
    artifacts_path = a.design_root / 'artifact_hashes.json'; artifacts = json.loads(artifacts_path.read_text())
    for name, digest in artifacts.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(a.design_root / name) != digest:
            raise ValueError('Original generator artifact changed')
    execution_path = a.design_root / 'execution.json'; execution = json.loads(execution_path.read_text())
    if sha(execution_path) != EXECUTION_SHA or execution['exit_code'] != 0 or execution['seed'] != 17 or execution['samples'] != 1 or execution['adapted'] or execution['mode'] != 'joint':
        raise ValueError('Not the original unchanged full-size draw')
    verification_path = a.design_root / 'design_verification.json'; verification = json.loads(verification_path.read_text())
    if len(verification['designs']) != 1:raise ValueError('Cannot choose among generated outputs')
    design = verification['designs'][0]; structure = a.design_root / design['file']
    if sha(structure) != STRUCTURE_SHA or design['sha256'] != STRUCTURE_SHA:raise ValueError('Generated CIF identity differs')
    from retro_gan.evaluation.joint_structure import read_atoms, geometry_report
    atoms, discarded = read_atoms(structure); geometry = geometry_report(atoms)
    payload = sequence_payload(geometry, design['chains'])
    a.output.mkdir(parents=True)
    inp = a.output / 'sequence_input.json'; inp.write_text(json.dumps(payload, indent=2) + '\n')
    geometry_path = a.output / 'original_generated_geometry.json'; geometry_path.write_text(json.dumps(geometry, indent=2) + '\n')
    manifest = {'design_id': DESIGN_ID, 'planned_attempt': row, 'planned_attempts': ref(a.plan),
        'earlier_predeclared_selection_plan': ref(earlier_path), 'all104_refold_memberships_unchanged': True,
        'generator_execution': ref(execution_path), 'generator_artifact_inventory': ref(artifacts_path),
        'generator_verification': ref(verification_path), 'reference_structure': ref(structure),
        'reference_mapping': {'protein_chain': 'A', 'rna_chain': 'B', 'protein_residue_offset': 0, 'rna_residue_offset': 0},
        'input': ref(inp), 'source_geometry': ref(geometry_path), 'source_discarded_atoms': len(discarded),
        'sequence_sha256': {c: geometry['chains'][c]['sequence_sha256'] for c in ('A', 'B')},
        'sequence_lengths': {'A': 585, 'B': 129}, 'RNA_backbone_bond_outliers_retained': geometry['chains']['B']['backbone_bond_outliers'],
        'RF3_settings_sha256': SETTINGS_SHA, 'preparer': ref(Path(__file__)),
        'RF3_model_input': 'Generated protein/RNA sequences only; no coordinates, templates, alignments, or source-family labels.',
        'reference_use': 'After-prediction diagnostic scaffold self-consistency only; not experimental accuracy or binding.',
        'calibration_limitation': 'RF3 performed poorly on binary native retron controls; agreement/disagreement is a limited diagnostic.',
        'sampling': 'Original fixed seed17 member of104-refold subset; one unchanged RF3 sample, no quality resampling.'}
    (a.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'input': ref(inp), 'manifest': ref(a.output / 'manifest.json'), 'RNA_bond_outliers_retained': manifest['RNA_backbone_bond_outliers_retained']}))


if __name__ == '__main__':main()
