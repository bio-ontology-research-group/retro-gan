"""Posthoc observed-coordinate RNA graphs; no folding or quality selection."""
import argparse
from collections import defaultdict
import importlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import warnings
import numpy as np

from retro_gan.evaluation.joint_structure import read_atoms, sha

BIOTITE_VERSION = '1.6.0'
BASEPAIRS_SHA256 = '5f984be24b219c76cae05a863c18671657e345eede0eae1ec3d4e16b43de0075'
BASE_ATOMS = {
    'A': frozenset('N9 C8 N7 C5 C6 N6 N1 C2 N3 C4'.split()),
    'G': frozenset('N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4'.split()),
    'C': frozenset('N1 C2 O2 N3 C4 N4 C5 C6'.split()),
    'U': frozenset('N1 C2 O2 N3 C4 O4 C5 C6'.split()),
}


def pinned_backend():
    version = importlib.metadata.version('biotite')
    module = importlib.import_module('biotite.structure.basepairs')
    source = Path(inspect.getsourcefile(module))
    if version != BIOTITE_VERSION or sha(source) != BASEPAIRS_SHA256:
        raise ValueError('RNA diagnostic requires the reviewed Biotite version and source')
    structure = importlib.import_module('biotite.structure')
    return structure, {'version': version, 'basepairs_source_sha256': sha(source)}


def residue_inventory(atoms, discarded, chain, offset=0):
    groups = defaultdict(list)
    for (c, position, _), row in atoms.items():
        if c == chain:
            groups[position].append(row)
    discarded_positions = {p for c, p, _ in discarded if c == chain}
    positions = sorted(set(groups) | discarded_positions)
    if not positions:
        raise ValueError('Explicit RNA chain is absent')
    records = []
    for position in positions:
        if position - offset < 1:
            raise ValueError('Residue offset produces a nonpositive mapped position')
        rows = groups[position]
        names = {r['residue'] for r in rows}
        name = next(iter(names)) if len(names) == 1 else None
        observed = {r['atom'] for r in rows}
        missing = sorted(BASE_ATOMS[name] - observed) if name in BASE_ATOMS else None
        eligible = name in BASE_ATOMS and not missing
        records.append({
            'source_chain': chain, 'source_position': position,
            'mapped_position': position - offset, 'residue': name,
            'observed_residue_names': sorted(names),
            'missing_base_heavy_atoms': missing,
            'pair_eligible': bool(eligible),
            'stacking_eligible': bool(eligible and "C1'" in observed),
            'missing_C1_prime': "C1'" not in observed,
            'unassessable_reason': None if eligible else (
                'missing_base_heavy_atoms' if name in BASE_ATOMS else
                'unsupported_or_ambiguous_chemistry' if rows else 'all_atoms_discarded'),
        })
    return records, groups


def native_graph(backend, inventory, groups, kind):
    """Map native residue-start indices back to original keys; never renumber gaps."""
    eligible = [r for r in inventory if r['pair_eligible' if kind == 'pairs' else 'stacking_eligible']]
    result = {'eligible_residues': len(eligible), 'status': 'assessed',
              'edges': [], 'warnings': [], 'involved_residues': 0,
              'fraction_of_eligible_residues': 0.0 if eligible else None}
    if len(eligible) < 2:
        result['status'] = 'insufficient_eligible_residues'
        return result
    rows = []; starts = {}
    for residue in eligible:
        starts[len(rows)] = residue
        rows.extend(sorted(groups[residue['source_position']], key=lambda r: r['atom']))
    array = backend.AtomArray(len(rows))
    original_coordinates = np.asarray([r['xyz'] for r in rows], dtype=np.float64)
    array.coord = original_coordinates
    array.chain_id = [r['chain'] for r in rows]
    array.res_id = [r['position'] for r in rows]
    array.res_name = [r['residue'] for r in rows]
    array.atom_name = [r['atom'] for r in rows]
    array.element = [r['element'] for r in rows]
    result['native_coordinate_dtype'] = str(array.coord.dtype)
    result['coordinate_conversion_max_absolute_error_angstrom'] = float(np.max(np.abs(array.coord - original_coordinates)))
    caught = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            edges = (backend.base_pairs(array, min_atoms_per_base=3, unique=False)
                     if kind == 'pairs' else backend.base_stacking(array, min_atoms_per_base=3))
        mapped = set()
        for i, j in edges:
            if int(i) not in starts or int(j) not in starts or int(i) == int(j):
                raise ValueError('Native graph returned invalid residue-start atom indices')
            mapped.add(tuple(sorted((starts[int(i)]['source_position'], starts[int(j)]['source_position']))))
        lookup = {r['source_position']: r for r in eligible}
        for first, second in sorted(mapped):
            result['edges'].append({'endpoints': [
                {key: lookup[p][key] for key in ('source_chain', 'source_position', 'mapped_position', 'residue')}
                for p in (first, second)]})
        result['involved_residues'] = len({p for edge in mapped for p in edge})
        result['fraction_of_eligible_residues'] = result['involved_residues'] / len(eligible)
    except Exception as error:
        result.update(status='unassessable_library_error', edges=None, involved_residues=None,
                      fraction_of_eligible_residues=None, error=f'{type(error).__name__}: {error}')
    result['warnings'] = [str(w.message) for w in caught]
    return result


def assess(path, chain, offset=0):
    backend, identity = pinned_backend()
    atoms, discarded = read_atoms(path)
    inventory, groups = residue_inventory(atoms, discarded, chain, offset)
    observed = sorted(p for p, rows in groups.items() if rows)
    gaps = [{'source_start': a + 1, 'source_end': b - 1,
             'mapped_start': a + 1 - offset, 'mapped_end': b - 1 - offset}
            for a, b in zip(observed, observed[1:]) if b > a + 1]
    graphs = {kind: native_graph(backend, inventory, groups, kind) for kind in ('pairs', 'stacking')}
    return {'schema_version': 'retro_gan.rna_geometry.v1',
            'status': 'partial' if any(g['status'] == 'unassessable_library_error' for g in graphs.values()) else 'assessed',
            'interpretation': 'posthoc_geometric_plausibility_not_hydrogen_bonds_binding_or_function',
            'structure_sha256': sha(path), 'implementation_sha256': sha(__file__),
            'reader_sha256': sha(inspect.getsourcefile(read_atoms)), 'library': identity,
            'mapping': {'RNA_chain': chain, 'residue_offset_subtracted': offset},
            'policy': {'canonical_complete_base_heavy_atoms_required': True,
                       'stacking_requires_observed_C1_prime': True,
                       'native_min_atoms_per_base': 3, 'native_unique_pairs': False,
                       'hydrogens_added': False, 'coordinates_completed': False,
                       'terminal_missingness': 'unknown_without_external_sequence_mapping',
                       'library_frames': 'standard_base_fit_to_observed_atoms_not_coordinate_completion',
                       'H_free_pairing': 'native_N_O_proximity_includes_nucleoside_sugar_atoms'},
            'observed_residues': len(observed), 'discarded_atom_keys': [list(k) for k in discarded if k[0] == chain],
            'coverage': {kind: {'observed_residues': len(observed),
                               'eligible_residues': graph['eligible_residues'],
                               'observed_unassessable_residues': len(observed) - graph['eligible_residues']}
                         for kind, graph in graphs.items()},
            'internal_unobserved_intervals': gaps, 'residues': inventory, **graphs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--structure', required=True, type=Path)
    parser.add_argument('--rna-chain', required=True)
    parser.add_argument('--rna-residue-offset', type=int, default=0)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    # Exclusive creation retains failures and prevents silently replacing a prior report.
    with args.output.open('x') as handle:
        try:
            report = assess(args.structure, args.rna_chain, args.rna_residue_offset)
        except Exception as error:
            json.dump({'status': 'unassessable', 'error': f'{type(error).__name__}: {error}',
                       'structure': str(args.structure), 'RNA_chain': args.rna_chain}, handle, indent=2)
            handle.write('\n')
            raise
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
