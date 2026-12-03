#!/usr/bin/env python3
"""Prepare the experimental-fragment intrinsic assessment without launching searches."""
import argparse
import json
from pathlib import Path

import numpy as np
from retro_gan.evaluation import joint_sequences as profiles
from retro_gan.evaluation import joint_structure as structure
from retro_gan.evaluation.joint_sequence_recovery import compare_sequence
from retro_gan.models.experimental_rfd4_training import validate_prepared

PLAN_SHA = '766989f49b75a29699a956ad635a2e2b4607da2c25b323b53dcd30e6f16c2259'
PREPARED_SHA = '6aaa6145d515b11327e42d0e0b2d567b30e49f0a02ac45029359f392529ac7f1'
POLYMERS = {'protein': ('rt', 'A', 'CA'), 'rna': ('rna', 'B', "C4'")}


def checked(ref):
    path = Path(ref['path'])
    if profiles.file_hash(path) != ref['sha256']:
        raise ValueError(f'Changed supplementary input: {path}')
    return path


def read(path):
    return json.loads(path.read_text())


def validate_rows(rows, planned, n):
    profiles.validate_index(rows, [row['design_id'] for row in planned])
    lookup = {row['design_id']: row for row in planned}
    if len(rows) != n or any(any(row.get(k) != v for k, v in lookup[row['design_id']].items()) for row in rows):
        raise ValueError('Assessment rows differ from frozen supplementary IDs or metadata')
    return rows


def templates(manifest):
    out = {}
    for case in manifest['cases']:
        atom_file = checked(case['files']['observed_atoms.jsonl'])
        atoms = {(row['chain'], row['position'], row['atom']): row for row in profiles.read_jsonl(atom_file)}
        seqs = {item['polymer']: item['sequence'] for item in case['chains']}
        for polymer, (_, chain, _) in POLYMERS.items():
            if structure.sequence_from_residues(structure.chain_residues(atoms, chain), chain) != seqs[polymer]:
                raise ValueError('Observed fragment atom mask and declared sequence disagree')
        out[case['case_id']] = (case, atoms, seqs)
    return out


def mapped_structure(row):
    path = checked({'path': row['structure_path'], 'sha256': row['structure_sha256']})
    atoms, _ = structure.read_atoms(path)
    if row['mode'] == 'joint':
        return structure.remap_chains(atoms, row['protein_chain'], row['rna_chain'],
                                      row['protein_residue_offset'], row['rna_residue_offset'])
    polymer = row['mode'].removesuffix('_only')
    _, chain, _ = POLYMERS[polymer]
    source = row[polymer + '_chain']
    offset = row[polymer + '_residue_offset']
    if {key[0] for key in atoms} != {source}:
        raise ValueError('Monomer atom table does not have exactly the recorded chain')
    result = {(chain, pos - offset, atom): r for (_, pos, atom), r in atoms.items()}
    if any(key[1] < 1 for key in result):
        raise ValueError('Monomer residue offset maps to a nonpositive position')
    return result


def monomer_template_fit(atoms, reference, chain, anchor):
    expected = [k for k in reference if k[0] == chain and k[2] == anchor]
    keys = [k for k in expected if k in atoms]
    result = {'reference_available_anchors': len(expected), 'mapped_anchors': len(keys), 'RMSD_angstrom': None}
    if len(keys) >= 3:
        a = np.array([atoms[k]['xyz'] for k in keys])
        b = np.array([reference[k]['xyz'] for k in keys])
        rotation, translation = structure.kabsch(a, b)
        result['RMSD_angstrom'] = float(np.sqrt(np.mean(np.sum((a @ rotation + translation - b)**2, axis=1))))
    return result


def verify_row(row, references):
    mode = row['mode']
    monomer = mode in {'protein_only', 'rna_only'}
    polymers = [mode.removesuffix('_only')] if monomer else list(POLYMERS)
    has_pose = mode in {'joint', 'protein_only', 'rna_only', 'observed_native_fragments'}
    row['geometry'] = None
    row['known_template_geometry'] = {}
    row['known_template_sequence'] = {}
    row['structure_sequence_verification'] = 'missing_native_structure' if has_pose else 'no_joint_generator_pose_for_derived_pair'
    if monomer:
        absent = next(key for key in POLYMERS if key not in polymers)
        row['searchable'][absent] = False
        row['sequence_issues'][absent] = 'polymer_not_requested_in_monomer'
        row['planned_length_audit'].pop(POLYMERS[absent][0])
        row['full_planned_lengths'] = all(v['matches_plan'] for v in row['planned_length_audit'].values())
    if mode == 'observed_native_fragments':
        atoms = references[row['case_id']][1]
    elif not has_pose:
        if row.get('structure_path'):
            raise ValueError('A derived pair has no joint generator coordinates')
        atoms = None
    elif row.get('structure_path'):
        try:
            atoms = mapped_structure(row)
        except (ValueError, KeyError, OSError) as exc:
            row['structure_sequence_verification'] = 'failed'
            row['structure_sequence_error'] = str(exc)
            row['searchable'] = dict.fromkeys(POLYMERS, False)
            atoms = None
    else:
        atoms = None
    if atoms is not None:
        expected = {POLYMERS[k][1]: row.get(POLYMERS[k][0] + '_sequence') for k in polymers}
        try:
            row['geometry'] = ({'chains': {chain: structure.chain_geometry(atoms, chain, seq)
                                         for chain, seq in expected.items()}} if monomer
                               else structure.geometry_report(atoms, expected))
            row['structure_sequence_verification'] = 'independently_checked'
            for k in polymers:
                chain = POLYMERS[k][1]
                if row['geometry']['chains'][chain]['exact_expected_sequence'] is not True:
                    row['sequence_issues'][k] = 'structure_sequence_mismatch'
                    row['searchable'][k] = False
        except (ValueError, KeyError, OSError) as exc:
            row['structure_sequence_verification'] = 'failed'
            row['structure_sequence_error'] = str(exc)
            row['searchable'] = dict.fromkeys(POLYMERS, False)
    for name, (case, reference, seqs) in references.items():
        if mode == 'observed_native_fragments':
            continue
        row['known_template_sequence'][name] = {
            'reference_split': case['study_split'],
            'comparisons': {polymer: compare_sequence(row.get(POLYMERS[polymer][0] + '_sequence'), seqs[polymer], polymer)
                            for polymer in polymers}}
        if atoms is None or not all(row['searchable'][k] for k in polymers):
            continue
        if any(len(seqs[k]) != len(row[POLYMERS[k][0] + '_sequence']) for k in polymers):
            continue
        if monomer:
            _, chain, anchor = POLYMERS[polymers[0]]
            comparison = monomer_template_fit(atoms, reference, chain, anchor)
        else:
            comparison = structure.compare_complex(atoms, reference)
            comparison.pop('primary_accuracy_eligible')
        row['known_template_geometry'][name] = {'reference_split': case['study_split'],
            'scope': 'descriptive equal-length positional fit against observed anchors; no native accuracy claim',
            'metrics': comparison}


def prepare(index, index_sha, plan_path, prepared_path, output):
    plan = read(checked({'path': str(plan_path), 'sha256': PLAN_SHA}))
    manifest_path = checked(plan['manifest'])
    manifest = read(manifest_path)
    protocol_path = checked(plan['protocol'])
    prepared = read(checked({'path': str(prepared_path), 'sha256': PREPARED_SHA}))
    validate_prepared(prepared, manifest, read(protocol_path))
    snapshot = read(checked({'path': str(index), 'sha256': index_sha}))
    index_data = snapshot.get('index', snapshot)
    paired = validate_rows(index_data['paired_rows'], plan['paired_rows'], 80)
    monomers = validate_rows(index_data['monomer_rows'], [r for r in plan['native_calls'] if r['mode'] != 'joint'], 40)
    observed = []
    refs = templates(manifest)
    for row in plan['observed_controls']:
        _, _, seqs = refs[row['case_id']]
        observed.append({**row, 'valid': True, 'condition': 'observed_experimental_fragment', 'panel_kind': 'observed',
            **{f'{prefix}_{field}': value for polymer, (prefix, _, _) in POLYMERS.items()
               for field, value in [('sequence', seqs[polymer]), ('sha256', profiles.digest(seqs[polymer]))]}})
    rows = [{**r, 'panel_kind': 'paired'} for r in paired] + [{**r, 'panel_kind': 'monomer'} for r in monomers] + observed
    expected = {r['design_id']: r for r in rows}
    training = [{'case_id': name, 'split': 'train', 'rt_sequence': seqs['protein'], 'rna_sequence': seqs['rna']}
                for name, (case, _, seqs) in refs.items() if case['study_split'] == 'train']
    prepared_result = profiles.prepare_rows(rows, expected, set(expected), training,
        Path('data/reference/rna_models'), Path('data/reference/general_retron_RT.hmm'), output,
        [index, plan_path, prepared_path, manifest_path, protocol_path, Path(__file__),
         *[Path(case['files']['observed_atoms.jsonl']['path']) for case, _, _ in refs.values()]],
        training_scope='Actual three observed TRAIN fragment pairs only; exclude VAL/EVAL and broader prior exposure',
        training_similarity_status='assessed_against_experimental_fragment_training',
        check_structure=lambda row: verify_row(row, refs))
    prepared_result.update(assessment_scope='Experimental observed processed fragments; strict profile hits are diagnostic only',
        panel_denominators={'paired': 80, 'monomer': 40, 'observed': 5})
    profiles.dump(output / 'prepared.json', prepared_result)
    return prepared_result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--index-sha256', required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.index, args.index_sha256, args.plan, args.prepared, args.output)
    print(json.dumps({'output': str(args.output), 'denominators': result['panel_denominators'],
                      'query_counts': {k: len(v) for k, v in result['query_lengths'].items()}}))
