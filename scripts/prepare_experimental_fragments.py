#!/usr/bin/env python3
"""Prepare a separate exposed experimental-fragment study; never teacher labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_retron_structure_scaffold import REQUIRED, SIDECHAIN, RNA_BASE
from retro_gan.evaluation.joint_structure import read_atoms, AA, RNA


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def assignments(case_ids):
    case_ids = list(case_ids)
    if set(case_ids) != {'Ec83_development', 'Eco7_Ec78', 'Eco8', 'ATPase_associated_IA', 'Kva2_IX'}:
        raise ValueError('The prospectively selected five groups changed')
    ranked = sorted((x for x in case_ids if x != 'Ec83_development'),
                    key=lambda x: hashlib.sha256(('experimental-fragments-v1:17:' + x).encode()).hexdigest())
    return {'Ec83_development': 'train', **dict(zip(ranked, ['train', 'train', 'validation', 'evaluation']))}


def extract(case, atoms, reference):
    """Exact observed atom selection; absent atoms stay absent and get masks."""
    selected = {}; mapping = []; chains = []; missing = []; missing_backbone = []
    for chain in case['chains']:
        canonical = chain['canonical_chain']; original = chain['original_label_chain']
        subset = {key: row for key, row in atoms.items() if key[0] == original}
        positions = sorted({key[1] for key in subset})
        if not positions or positions != list(range(positions[0], positions[-1] + 1)):
            raise ValueError('Internal unresolved interval or empty chain; no gap concatenation')
        if positions != chain['observed_residue_positions']:
            raise ValueError('Actual retained positions differ from frozen experimental inventory')
        alphabet = AA if canonical == 'A' else RNA
        sequence = ''
        for new, old in enumerate(positions, 1):
            rows = [r for (c, p, _), r in subset.items() if p == old]
            names = {r['residue'] for r in rows}
            if len(names) != 1 or next(iter(names)) not in alphabet:
                raise ValueError('Unsupported experimental residue chemistry')
            residue_name = next(iter(names)); letter = alphabet[residue_name]
            if chain['deposited_sequence'][old - 1] != letter:
                raise ValueError('Observed residue differs from deposited sequence')
            sequence += letter
            names_present = {r['atom'] for r in rows}
            expected = (set(('N CA C O ' + SIDECHAIN[letter]).split()) if canonical == 'A'
                        else REQUIRED['B'] | {'OP1', 'OP2'} | set(RNA_BASE[letter].split()))
            absent = sorted(expected - names_present)
            required_absent = sorted(REQUIRED[canonical] - names_present)
            identity = {'canonical_chain': canonical, 'canonical_residue': new,
                        'source_label_chain': original, 'source_label_position': old}
            mapping.append({**identity, 'residue_name': residue_name, 'sequence_letter': letter,
                            'atom_names': sorted(names_present), 'expected_canonical_heavy_atoms': sorted(expected),
                            'missing_canonical_heavy_atoms': absent})
            if absent: missing.append({**identity, 'missing_atoms': absent})
            if required_absent: missing_backbone.append({**identity, 'missing_atoms': required_absent})
            for row in rows:
                key = (canonical, old, row['atom'])
                ref = reference.get(key)
                if ref is None or any(ref[k] != value for k, value in {
                    'source_label_chain': original, 'residue_name': row['residue'],
                    'element': row['element'], 'xyz': row['xyz'], 'occupancy': row['occupancy']}.items()):
                    raise ValueError('Original atom disagrees with frozen observed target')
                selected[(canonical, new, row['atom'])] = {**row, **identity, 'chain': canonical, 'position': new}
        chains.append({'canonical_chain': canonical, 'polymer': 'protein' if canonical == 'A' else 'rna',
                       'sequence': sequence, 'sequence_sha256': hashlib.sha256(sequence.encode()).hexdigest(),
                       'length': len(sequence), 'deposited_length': chain['deposited_length'],
                       'source_label_chain': original, 'source_positions': positions,
                       'omitted_terminal_positions': chain['unobserved_residue_positions'],
                       'internal_gaps': []})
    if len(selected) != len(reference):
        raise ValueError('Frozen reference contains additional selected atoms')
    return selected, mapping, chains, missing, missing_backbone


def serialize_pdb(atoms, path):
    lines = []
    for serial, (key, row) in enumerate(sorted(atoms.items()), 1):
        chain, position, name = key
        atom_name = name if len(name) == 4 else ' ' + name.ljust(3)
        x, y, z = row['xyz']
        lines.append(f'ATOM  {serial:5d} {atom_name} {row["residue"]:>3s} {chain}{position:4d}    '
                     f'{x:8.3f}{y:8.3f}{z:8.3f}{row["occupancy"]:6.2f}{row["bfactor"]:6.2f}'
                     f'          {row["element"]:>2s}  \n')
    path.write_text(''.join(lines) + 'END\n')
    parsed, discarded = read_atoms(path)
    if discarded or set(parsed) != set(atoms):
        raise ValueError('Observed PDB atom identity did not roundtrip')
    for key, row in atoms.items():
        if any(parsed[key][k] != row[k] for k in ['xyz', 'occupancy', 'bfactor', 'residue', 'element']):
            raise ValueError('PDB serialization changed an observed coordinate or atom property')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=Path('configs/joint_codesign/experimental_fragments_v1.json'))
    parser.add_argument('--output', type=Path, default=Path('data/structure_reference/experimental_fragments_v1'))
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text()); source = Path(protocol['source_manifest']['path'])
    if sha(source) != protocol['source_manifest']['sha256']:
        raise ValueError('Original experimental transfer manifest changed')
    inventory = json.loads(source.read_text()); cases = {x['case_id']: x for x in inventory['cases']}
    split = assignments(protocol['partition']['assignments'])
    if split != protocol['partition']['assignments']:
        raise ValueError('Frozen prospective group split changed')
    if args.output.exists():
        raise ValueError('New output required; old studies and partial evidence preserved')
    args.output.mkdir(parents=True); records = []
    for case_id, study_split in split.items():
        case = cases[case_id]; source_path = Path(case['source_coordinate_path'])
        reference_path = source.parent / case_id / 'observed_target_atoms.jsonl'
        if sha(source_path) != case['source_coordinate_sha256'] or sha(reference_path) != case['files']['observed_target_atoms.jsonl']['sha256']:
            raise ValueError('Experimental coordinate/reference hash changed')
        atoms, discarded = read_atoms(source_path)
        reference_rows = [json.loads(x) for x in reference_path.read_text().splitlines()]
        reference = {(r['canonical_chain'], r['full_deposited_sequence_position'], r['atom_name']): r for r in reference_rows}
        if len(reference) != len(reference_rows): raise ValueError('Duplicate reference atom identity')
        selected, mapping, chains, missing, missing_backbone = extract(case, atoms, reference)
        directory = args.output / case_id; directory.mkdir()
        serialize_pdb(selected, directory / 'input.pdb')
        for name, rows in [('observed_atoms', list(selected.values())), ('residue_mapping', mapping)]:
            (directory / (name + '.jsonl')).write_text(''.join(json.dumps(x, sort_keys=True) + '\n' for x in rows))
        records.append({'case_id': case_id, 'evaluation_group': case_id, 'study_split': study_split,
                        'pdb_id': case['pdb_id'], 'all_group_pdb_ids': case['group_pdb_ids'],
                        'source_coordinate': {'path': str(source_path), 'sha256': sha(source_path)},
                        'source_observed_reference': {'path': str(reference_path), 'sha256': sha(reference_path)},
                        'old_primary_role': case['role'], 'previously_exposed': True,
                        'evidence_type': 'experimental_observed_fragment', 'chains': chains,
                        'atom_count': len(selected), 'atom_counts_by_chain': dict(Counter(k[0] for k in selected)),
                        'missing_canonical_heavy_atoms': missing, 'missing_required_backbone_atoms': missing_backbone,
                        'source_discarded_atom_count_all_chains': len(discarded),
                        'native_AE_training_eligibility': 'not_yet_tested',
                        'original_assembly_context': case['native_context'],
                        'files': {p.name: {'path': str(p), 'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted(directory.iterdir())}})
    manifest = {'study_id': protocol['study_id'], 'status': 'observed_atom_inventory_complete_native_gate_pending',
                'protocol': {'path': str(args.protocol), 'sha256': sha(args.protocol)},
                'implementation': {'path': __file__, 'sha256': sha(__file__)},
                'source_transfer_manifest': protocol['source_manifest'], 'cases': records,
                'counts': dict(Counter(x['study_split'] for x in records)),
                'all_groups_previously_exposed': True, 'primary_catalog_protocol_unchanged': True,
                'coordinates_imputed': False, 'qualified_teacher_labels_created': False,
                'scientific_training_executed': False, 'scope': protocol['scope']}
    write(args.output / 'manifest.json', manifest)
    print(json.dumps({'output': str(args.output), 'groups': manifest['counts'],
                      'observed_atoms': sum(x['atom_count'] for x in records),
                      'missing_backbone_residues': sum(len(x['missing_required_backbone_atoms']) for x in records)}))


if __name__ == '__main__':
    main()
