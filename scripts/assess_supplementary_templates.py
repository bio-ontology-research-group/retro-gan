#!/usr/bin/env python3
"""Optional cross-length US-align comparison against all five observed fragments."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess

from prepare_supplementary_intrinsic import checked, mapped_structure, read, templates
from retro_gan.evaluation import joint_sequences as profiles

TOOL = Path('outputs/tools/usalign-23f14ff/USalign')
TOOL_SHA = '712f140332145538c8d92f60b5801c47b57a5e2713ad4a915599114c8bc2092b'
MANIFEST_SHA = '76340909a3ec5a41bc44b31eb5e66167399449f85270ca87b8736cdafc5ea3aa'
ANCHORS = {'protein': ('A', 'CA', 'protein'), 'rna': ('B', "C3'", 'RNA')}
COLUMNS = ['#PDBchain1', 'PDBchain2', 'TM1', 'TM2', 'RMSD', 'ID1', 'ID2', 'IDali', 'L1', 'L2', 'Lali']


def ref(path):
    return {'path': str(path), 'sha256': profiles.file_hash(path)}


def anchor_pdb(atoms, polymer, path):
    chain, anchor, _ = ANCHORS[polymer]
    sites = sorted((key[1], row) for key, row in atoms.items() if key[0] == chain and key[2] == anchor)
    with path.open('x') as handle:
        for i, (position, row) in enumerate(sites, 1):
            x, y, z = row['xyz']
            handle.write(f"ATOM  {i:5d}  {anchor:<3s} {row['residue']:>3s} {chain}{position:4d}    "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}           C\n")
        handle.write('END\n')
    return len(sites)


def align(executable, query, target, polymer, n_query, n_target):
    _, anchor, molecule = ANCHORS[polymer]
    command = [str(executable), str(query), str(target), '-mol', molecule, '-atom', f' {anchor:<3s}', '-outfmt', '2']
    proc = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    if proc.returncode != 0:
        raise ValueError(f'US-align exited with {proc.returncode}: {proc.stderr.strip()}')
    rows = list(csv.reader(proc.stdout.splitlines(), delimiter='\t'))
    if len(rows) != 2 or rows[0] != COLUMNS or len(rows[1]) != len(COLUMNS):
        raise ValueError('Expected one US-align tabular alignment')
    line = dict(zip(COLUMNS, rows[1]))
    lengths = [int(line[key]) for key in ('L1', 'L2', 'Lali')]
    if lengths[:2] != [n_query, n_target] or not 0 < lengths[2] <= min(lengths[:2]):
        raise ValueError('US-align parsed anchor counts differ from preserved masks')
    score1, score2, rmsd, identity = (float(line[key]) for key in ('TM1', 'TM2', 'RMSD', 'IDali'))
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (score1, score2, identity)) or not math.isfinite(rmsd) or rmsd < 0:
        raise ValueError('US-align returned invalid metrics')
    return {'query_anchor_normalized_TM': score1, 'template_anchor_normalized_TM': score2,
            'aligned_anchors': lengths[2], 'query_aligned_fraction': lengths[2] / n_query,
            'template_aligned_fraction': lengths[2] / n_target, 'RMSD_angstrom': rmsd,
            'aligned_sequence_identity_fraction': identity, 'raw_stdout': proc.stdout, 'raw_stderr': proc.stderr}


def prepare(intrinsic, intrinsic_sha, observed, output):
    checked({'path': str(intrinsic / 'prepared.json'), 'sha256': intrinsic_sha})
    receipt = profiles.verify(intrinsic)
    if receipt.get('panel_denominators') != {'paired': 80, 'monomer': 40, 'observed': 5}:
        raise ValueError('Supplementary intrinsic assessment required')
    observed = checked({'path': str(observed), 'sha256': MANIFEST_SHA})
    known = templates(read(observed))
    output.mkdir(parents=True)
    scaffold = output / 'anchors'
    scaffold.mkdir()
    targets = {}
    for i, (case, (record, atoms, seqs)) in enumerate(known.items()):
        for polymer in ANCHORS:
            path = scaffold / f'reference-{i}-{polymer}.pdb'
            n = anchor_pdb(atoms, polymer, path)
            targets[case, polymer] = dict(ref(path), anchor_count=n, fragment_length=len(seqs[polymer]),
                                          case_id=case, reference_split=record['study_split'])
    matrix = []
    for i, row in enumerate(profiles.read_jsonl(intrinsic / 'records.jsonl')):
        mode = row['mode']
        if mode not in {'joint', 'protein_only', 'rna_only'}:
            continue
        usable = row.get('structure_sequence_verification') == 'independently_checked'
        atoms = mapped_structure(row) if usable else None
        for polymer in ANCHORS if mode == 'joint' else [mode.removesuffix('_only')]:
            query = None
            chain = ANCHORS[polymer][0]
            if atoms is not None and row['geometry']['chains'][chain]['exact_expected_sequence']:
                path = scaffold / f'query-{i:03d}-{polymer}.pdb'
                count = anchor_pdb(atoms, polymer, path)
                if count >= 3:
                    query = dict(ref(path), anchor_count=count,
                                 planned_fragment_length=row['rt_length' if polymer == 'protein' else 'rna_length'],
                                 decoded_fragment_length=row['geometry']['chains'][chain]['residues'])
            for case in known:
                matrix.append({'design_id': row['design_id'], 'case_id': row['case_id'], 'polymer': polymer,
                    'source_valid': row['valid'], 'source_failure_reasons': row.get('failure_reasons', []),
                    'source_structure_sha256': row.get('structure_sha256'), 'query': query,
                    'template': targets[case, polymer]})
    profiles.dump(output / 'alignment_plan.json', {
        'status': 'prepared_no_alignment', 'intrinsic': ref(intrinsic / 'prepared.json'), 'observed': ref(observed),
        'US_align': {'path': str(TOOL), 'sha256': TOOL_SHA, 'source_commit': '23f14ffcf8647f2dc1c0e01043db3a7f3a661c28'},
        'scope': 'Single-polymer structural similarity to five observed fragments. Generated residue positions and observed anchor masks are retained. PDB anchor coordinates are serialized to 0.001 Å. Neither TM-score nor the five-template panel excludes pretraining memorization.',
        'rows': matrix})
    return len(matrix), sum(row['query'] is not None for row in matrix)


def run(plan_path, plan_sha, output):
    plan = read(checked({'path': str(plan_path), 'sha256': plan_sha}))
    if plan['US_align']['sha256'] != TOOL_SHA:
        raise ValueError('Unreviewed alignment tool')
    executable = checked(plan['US_align']).resolve()
    output.mkdir(parents=True)
    with (output / 'alignments.jsonl').open('x') as result:
        for row in plan['rows']:
            query, target = row['query'], row['template']
            if query is None:
                row.update(status='unavailable_generated_anchor_structure', alignment=None)
            elif target['anchor_count'] < 3:
                row.update(status='insufficient_observed_anchors', alignment=None)
            else:
                try:
                    row.update(status='assessed', alignment=align(executable, checked(query), checked(target), row['polymer'],
                               query['anchor_count'], target['anchor_count']))
                except (ValueError, subprocess.TimeoutExpired) as exc:
                    row.update(status='alignment_failed', alignment=None, error=str(exc))
            print(json.dumps(row), file=result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    pre = sub.add_parser('prepare')
    pre.add_argument('--intrinsic', type=Path, required=True)
    pre.add_argument('--intrinsic-sha256', required=True)
    pre.add_argument('--observed', type=Path, required=True)
    pre.add_argument('--output', type=Path, required=True)
    exe = sub.add_parser('run')
    exe.add_argument('--plan', type=Path, required=True)
    exe.add_argument('--plan-sha256', required=True)
    exe.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'prepare':
        total, ready = prepare(args.intrinsic, args.intrinsic_sha256, args.observed, args.output)
        print(f'{total} fixed comparison rows, {ready} available anchor comparisons')
    else:
        run(args.plan, args.plan_sha256, args.output)
