#!/usr/bin/env python3
"""Uniform posthoc intrinsic RNA graphs; preserve planned missing structures."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from prepare_joint_rf3_panel import portable_record, ref, sha, selected_rows
from retro_gan.models import joint_benchmark
from retro_gan.evaluation import rna_geometry as core

CORE_SHA = '238042034eecb42267cfeeae49ae740ad15b654777fef0f9efd72d0f18e8b76c'
READER_SHA = '27327b632db33de1d3ad3b0ac08860b856dc894829828e098beec5e7737e21cc'


def load(path):
    return json.loads(Path(path).read_text())


def checked(entry):
    path = Path(entry['path'])
    if sha(path) != entry['sha256']:
        raise ValueError('Artifact changed: ' + str(path))
    return path


def mapping(chain, offset):
    if not isinstance(chain, str) or not chain or type(offset) is not int:
        raise ValueError('Explicit RNA chain and integer residue offset required')
    return {'RNA_chain': chain, 'residue_offset_subtracted': offset}


def cache_key(source, coordinates):
    return (source['sha256'], coordinates['RNA_chain'], coordinates['residue_offset_subtracted'],
            CORE_SHA, READER_SHA, core.BIOTITE_VERSION, core.BASEPAIRS_SHA256)


def verified_cache(entry, source, coordinates):
    report = load(checked(entry))
    if (report.get('structure_sha256') != source['sha256'] or report.get('mapping') != coordinates
            or report.get('implementation_sha256') != CORE_SHA or report.get('reader_sha256') != READER_SHA
            or report.get('library') != {'version': core.BIOTITE_VERSION, 'basepairs_source_sha256': core.BASEPAIRS_SHA256}
            or report.get('status') != 'assessed'
            or any(report.get(k, {}).get('status') != 'assessed' for k in ('pairs', 'stacking'))):
        raise ValueError('Cached graph identity, mapping or assessment mismatch')
    return report


def validate_rows(rows):
    ids = [row['id'] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate sidecar row IDs')
    for row in rows:
        if row['source'] is not None:
            mapping(row['mapping']['RNA_chain'], row['mapping']['residue_offset_subtracted'])
        elif row['mapping'] is not None:
            raise ValueError('Unavailable structure must not acquire a guessed mapping')


def verify_observed_reference(row):
    """Original chain selection must reproduce the curated observed atom mask exactly."""
    atoms, _ = core.read_atoms(checked(row['source']))
    chain = row['mapping']['RNA_chain']
    actual = {(p, a): (r['residue'], r['element'], r['xyz'], r['occupancy'])
              for (c, p, a), r in atoms.items() if c == chain}
    expected = {}
    for item in map(json.loads, checked(row['observed_reference']).read_text().splitlines()):
        if item['canonical_chain'] != 'B': continue
        if item['source_label_chain'] != chain: raise ValueError('Observed RNA chain mapping differs')
        key = (item['full_deposited_sequence_position'], item['atom_name'])
        if key in expected: raise ValueError('Duplicate observed reference atom')
        expected[key] = (item['residue_name'], item['element'], item['xyz'], item['occupancy'])
    if actual != expected: raise ValueError('Original RNA atoms differ from curated observed reference')


def prediction_source(output, expected_input_sha=None):
    """Use the recorded single selected RF3 output, never enumerate and choose a new sample."""
    output = Path(output); execution = output / 'execution.json'
    if not execution.exists():
        return None, [], 'prediction_not_available_at_manifest_creation'
    outcome = load(execution)
    if outcome.get('status') != 'completed':
        return None, [ref(execution)], 'prediction_' + str(outcome.get('status', 'unknown'))
    prepared = output / 'prepared.json'
    if outcome['prepared_sha256'] != sha(prepared):
        raise ValueError('RF3 execution/preparation mismatch')
    prep = load(prepared)
    if expected_input_sha is not None and prep['identity']['input_sha256'] != expected_input_sha:
        raise ValueError('RF3 input identity mismatch')
    if not prep['native_parser_audit']['chains'].get('B'):
        raise ValueError('RF3 canonical RNA chain was not audited')
    targets = [(name, digest) for name, digest in outcome['artifact_hashes'].items()
               if name.endswith('_model.cif') and len(Path(name).parts) == 3]
    if len(targets) != 1:
        raise ValueError('Expected one recorded RF3 selected structure')
    name, digest = targets[0]; source = {'path': str(output/name), 'sha256': digest}
    checked(source)
    return source, [ref(execution), ref(prepared)], 'available_recorded_prediction'


def prepare(config, output):
    spec = load(config)
    for entry in list(spec['refs'].values()) + spec['records'] + spec.get('cache_reports', []):
        checked(entry)
    output.mkdir(parents=True, exist_ok=False); (output/'records').mkdir()
    records = []; relocations = []
    for i, entry in enumerate(spec['records']):
        converted = []; changes = []
        for row in map(json.loads, checked(entry).read_text().splitlines()):
            new, changed = portable_record(row); converted.append(new)
            changes.append({'design_id': row['design_id'], 'changes': changed})
        path = output/'records'/f'{i:03d}.jsonl'
        path.write_text(''.join(json.dumps(r, sort_keys=True)+'\n' for r in converted))
        records.append(path); relocations.append({'original': entry, 'derived': ref(path), 'changes': changes})
    refs = spec['refs']; planned = checked(refs['planned']); plan = load(planned)
    joint_benchmark.index(SimpleNamespace(planned=planned, pairs=checked(refs['pairs']), records=records, output=output/'index'))
    index_path = output/'index/design_index.jsonl'
    index = [json.loads(line) for line in index_path.read_text().splitlines()]
    selected = selected_rows(plan, index)
    ledger = load(checked(refs['refold_ledger']))
    ledger_by_id = {r['design_id']: r for r in ledger['cases']}
    if len(ledger_by_id) != 104 or set(ledger_by_id) != {r['design_id'] for r in selected}:
        raise ValueError('Missing, duplicate or changed fixed RF3 membership')
    rows = []
    for row in index:
        # Independent pairs, swaps and genomic sequences have no source joint structure.
        source = None; coords = None
        if row.get('structure_path'):
            if row['mode'] not in ('joint', 'joint_redesign'):
                raise ValueError('Non-joint row unexpectedly has joint coordinates')
            source = {'path': row['structure_path'], 'sha256': row['structure_sha256']}; checked(source)
            coords = mapping(row['rna_chain'], row['rna_residue_offset'])
        rows.append({'id': 'source:'+row['design_id'], 'category': 'planned_source', 'condition': row['condition'],
                     'source': source, 'mapping': coords, 'source_valid': row['valid'],
                     'availability': 'available_source_structure' if source else 'no_source_structure',
                     'source_failure_reasons': row['failure_reasons']})
    for row in selected:
        item = ledger_by_id[row['design_id']]; reuse = item.get('reused_prediction')
        commands = item.get('commands'); directory = None
        if reuse:
            directory = reuse['output']
        elif commands:
            command = commands['predict']; directory = command[command.index('--output')+1]
        source, evidence, status = (prediction_source(directory, item['input']['sha256']) if directory
                                    else (None, [], 'no_prediction_registered_in_bound_ledger'))
        rows.append({'id': 'refold:'+row['design_id'], 'category': 'fixed_RF3', 'condition': row['condition'],
                     'source': source, 'mapping': mapping('B', 0) if source else None,
                     'evidence': evidence, 'availability': status})
    panel = load(checked(refs['experimental_panel'])); summary = load(checked(refs['experimental_summary']))
    by_case = {row['case_id']: row for row in summary['cases']}
    if len(panel['cases']) != 7 or len(by_case) != 7 or set(by_case) != {r['case_id'] for r in panel['cases']}:
        raise ValueError('All seven experimental controls required')
    for case in panel['cases']:
        outcome = by_case[case['case_id']]; binding = outcome['reference_binding']
        if binding['panel_sha256'] != refs['experimental_panel']['sha256']:
            raise ValueError('Experimental reference panel changed')
        observed = {'path': outcome['observed_atoms'], 'sha256': binding['observed_atoms_sha256']}; checked(observed)
        chain, = [c for c in case['chains'] if c['canonical_chain'] == 'B']
        source = {'path': case['source_coordinate_path'], 'sha256': case['source_coordinate_sha256']}; checked(source)
        rows.append({'id': 'experimental:'+case['case_id'], 'category': 'experimental_observed', 'condition': case['role'],
                     'source': source, 'mapping': mapping(chain['original_label_chain'], 0),
                     'expected_observed_positions': chain['observed_residue_positions'],
                     'deposited_RNA_length': chain['deposited_length'], 'observed_reference': observed,
                     'availability': 'observed_original_coordinates_no_gap_filling', 'reference_binding': binding})
        source, evidence, status = prediction_source(outcome['output_directory'], binding['input_sha256'])
        rows.append({'id': 'experimental_refold:'+case['case_id'], 'category': 'experimental_RF3', 'condition': case['role'],
                     'source': source, 'mapping': mapping('B', 0) if source else None,
                     'evidence': evidence, 'availability': status, 'reference_binding': binding})
    validate_rows(rows)
    if Counter(r['category'] for r in rows) != {'planned_source': 200, 'fixed_RF3': 104, 'experimental_observed': 7, 'experimental_RF3': 7}:
        raise ValueError('Changed planned denominators')
    manifest = {'schema_version': 'retro_gan.rna_geometry_batch.v1', 'status': 'prepared_not_assessed',
                'implementation_sha256': sha(__file__), 'core_sha256': CORE_SHA, 'reader_sha256': READER_SHA,
                'refs': {**refs, 'config': ref(config), 'index': ref(index_path),
                         'index_manifest': ref(output/'index/design_index_manifest.json')},
                'relocations': relocations, 'cache_reports': spec.get('cache_reports', []), 'rows': rows,
                'counts': dict(Counter(r['category'] for r in rows)),
                'available_counts': dict(Counter(r['category'] for r in rows if r['source'])),
                'interpretation': 'Intrinsic geometry only; no inferred gap/orientation correspondence or cross-structure ranking. Availability frozen at preparation; no prediction reruns.'}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({k:manifest[k] for k in ('counts','available_counts')}))


def run(manifest_path, output):
    manifest = load(manifest_path)
    if manifest['implementation_sha256'] != sha(__file__) or sha(core.__file__) != CORE_SHA:
        raise ValueError('Batch or graph implementation changed')
    import inspect
    if sha(inspect.getsourcefile(core.read_atoms)) != READER_SHA:
        raise ValueError('Atom reader changed')
    core.pinned_backend()
    for entry in manifest['refs'].values(): checked(entry)
    validate_rows(manifest['rows'])
    cache = {}
    for entry in manifest.get('cache_reports', []):
        report = load(checked(entry)); source = {'sha256': report['structure_sha256']}
        verified_cache(entry, source, report['mapping'])
        cache[cache_key(source, report['mapping'])] = (report, entry)
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for number, row in enumerate(manifest['rows']):
        result = {**row, 'status': 'unavailable', 'report': None, 'reused_from': None}
        if row['source']:
            try:
                path = checked(row['source']); key = cache_key(row['source'], row['mapping'])
                for entry in row.get('evidence', []): checked(entry)
                if row.get('observed_reference'): verify_observed_reference(row)
                if key in cache:
                    report, evidence = cache[key]; result['reused_from'] = evidence
                else:
                    report = core.assess(path, row['mapping']['RNA_chain'], row['mapping']['residue_offset_subtracted'])
                if row.get('expected_observed_positions') is not None:
                    positions = [r['source_position'] for r in report['residues'] if r['observed_residue_names']]
                    if positions != row['expected_observed_positions']:
                        raise ValueError('Observed experimental RNA position mapping mismatch')
                destination = output/f'{number:03d}.json'
                destination.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
                result.update(status=report['status'], report=ref(destination),
                              graph_status={k:report[k]['status'] for k in ('pairs','stacking')})
                if report['status'] == 'assessed': cache[key] = (report, ref(destination))
            except Exception as error:
                result.update(status='unassessable', error=f'{type(error).__name__}: {error}')
        results.append(result)
        (output/'rows.jsonl').write_text(''.join(json.dumps(r, sort_keys=True)+'\n' for r in results))
    summary = {'manifest': ref(manifest_path), 'planned_rows': len(manifest['rows']), 'retained_rows': len(results),
               'status_counts': dict(Counter(r['status'] for r in results)),
               'by_category': {category: dict(Counter(r['status'] for r in results if r['category']==category))
                               for category in manifest['counts']},
               'graph_status_counts': {kind: dict(Counter(r.get('graph_status', {}).get(kind, 'unavailable') for r in results))
                                       for kind in ('pairs','stacking')},
               'exact_structure_and_mapping_cache_hits': sum(r['reused_from'] is not None for r in results),
               'scope': manifest['interpretation']}
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='phase',required=True)
    p=sub.add_parser('prepare');p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('run');p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.phase=='prepare': prepare(args.config,args.output)
    else: run(args.manifest,args.output)
