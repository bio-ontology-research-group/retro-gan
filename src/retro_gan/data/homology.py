"""Stage exhaustive pairwise alignments and audit partner clusters before splitting.

The run subcommand belongs in a CPU allocation for large datasets. No partition
is selected here: component/family support is reviewed before freezing splits.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess

from .candidate_pairs import file_hash, stable_id
from .schema import read_jsonl, validate_record, write_jsonl
from retro_gan.evaluation.splits import components

POLICY = {'rt_identity': .7, 'rna_identity': .8, 'both_sequence_coverage': .8,
          'near_duplicate_identity': .9, 'rna_containment_enabled': True,
          'rna_containment_identity': .9, 'rna_containment_shorter_coverage': .9,
          'rna_containment_min_aligned_nt': 60,
          'source_RT_fragment_identity': .7, 'source_RT_fragment_shorter_coverage': .8,
          'source_RT_fragment_min_aligned_aa': 100}
FIELDS = ['query', 'target', 'fident', 'qcov', 'tcov', 'qlen', 'tlen', 'qstart', 'qend', 'tstart', 'tend']


def verify_prepared(directory):
    manifest = json.loads((directory / 'prepared.json').read_text())
    for name, expected in manifest['file_sha256'].items():
        if file_hash(directory / name) != expected:
            raise ValueError('prepared homology input changed: ' + name)
    return manifest


def prepare(paths, output, rna_containment=True, development_paths=(), external_paths=()):
    records, seen = [], set()
    roles = [(path, None) for path in paths] + [(path, 'prior_development') for path in development_paths] + [(path, 'reserved_external_source') for path in external_paths]
    if len({Path(path).resolve() for path, role in roles}) != len(roles):
        raise ValueError('source path supplied more than once or with conflicting roles')
    for path, role in roles:
        for row in read_jsonl(path):
            validate_record(row, require_pair=True)
            if row['pair_id'] in seen:
                raise ValueError('duplicate pair_id across benchmark sources')
            seen.add(row['pair_id'])
            row['benchmark_role'] = role or row.get('benchmark_role', 'primary_candidate')
            records.append(row)
    if not records:
        raise ValueError('no pairs to cluster')
    sequences = {'rt': {}, 'rna': {}}
    for row in records:
        for kind in sequences:
            sequences[kind][row[kind + '_sha256']] = row[kind + '_sequence']
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / 'pairs.jsonl', records)
    for kind, lookup in sequences.items():
        with (output / (kind + '.fasta')).open('w') as handle:
            for key, sequence in sorted(lookup.items()):
                handle.write('>' + key + '\n' + (sequence.replace('U', 'T') if kind == 'rna' else sequence) + '\n')
    (output / 'sequence_index.json').write_text(json.dumps({kind: {key: len(seq) for key, seq in lookup.items()} for kind, lookup in sequences.items()}, indent=2) + '\n')
    manifest = {'policy': {**POLICY, 'rna_containment_enabled': rna_containment},
                'n_pairs': len(records), 'unique_sequences': {kind: len(lookup) for kind, lookup in sequences.items()},
                'source_provenance': [{'path': str(path), 'sha256': file_hash(path), 'override_role': role} for path, role in roles],
                'file_sha256': {name: file_hash(output / name) for name in ('pairs.jsonl', 'rt.fasta', 'rna.fasta', 'sequence_index.json')},
                'partition_status': 'not_selected_pending_component_and_family_support_review',
                'rna_orientation': 'U_to_T_for_alignment; both strands searched as conservative leakage safeguard'}
    (output / 'prepared.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def alignment_command(executable, directory, kind, n, threads):
    return [str(executable), 'easy-search', str(directory / (kind + '.fasta')),
            str(directory / (kind + '.fasta')), str(directory / (kind + '_alignments.tsv')),
            str(directory / (kind + '_work')), '--threads', str(threads), '--prefilter-mode', '2',
            '--search-type', '1' if kind == 'rt' else '3', '--alignment-mode', '3',
            '--min-seq-id', '0.7' if kind == 'rt' else '0.8', '-c', '0',
            '--max-seqs', str(n), '--max-accept', str(n), '--max-rejected', str(n),
            '-e', '1000000', '--mask', '0', '--comp-bias-corr', '0',
            '--format-output', ','.join(FIELDS), '--remove-tmp-files', '1'] + (['--strand', '2'] if kind == 'rna' else [])


def run(directory, executable, threads):
    manifest = verify_prepared(directory)
    if (directory / 'run.json').exists() or any((directory / (kind + '_alignments.tsv')).exists() for kind in ('rt', 'rna')):
        raise ValueError('alignment outputs already exist; use a fresh preparation')
    resolved = shutil.which(str(executable))
    if resolved is None:
        raise ValueError('MMseqs executable is unavailable')
    version = subprocess.run([resolved, 'version'], check=True, capture_output=True, text=True).stdout.strip()
    commands = []
    for kind in ('rt', 'rna'):
        command = alignment_command(resolved, directory, kind, manifest['unique_sequences'][kind], threads)
        with (directory / (kind + '_alignment.log')).open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        commands.append(command)
    run_manifest = {'mmseqs_version': version, 'executable': resolved, 'executable_file_sha256': file_hash(resolved),
                    'prepared_sha256': file_hash(directory / 'prepared.json'), 'commands': commands,
                    'file_sha256': {kind + '_alignments.tsv': file_hash(directory / (kind + '_alignments.tsv')) for kind in ('rt', 'rna')},
                    'search_mode': 'all_vs_all_no_prefilter; local alignment identity, both RNA orientations'}
    (directory / 'run.json').write_text(json.dumps(run_manifest, indent=2) + '\n')
    return run_manifest


def qualifying_edges(path, lengths, kind, policy, near_duplicate=False, source_fragment_ids=None):
    edges, seen_self = set(), set()
    threshold = policy['near_duplicate_identity'] if near_duplicate else policy[kind + '_identity']
    containment_edges = 0
    with Path(path).open() as handle:
        for row in csv.DictReader(handle, delimiter='\t', fieldnames=FIELDS):
            if None in row or any(row[field] is None for field in FIELDS):
                raise ValueError('malformed alignment row')
            q, t = row['query'], row['target']
            if q not in lengths or t not in lengths:
                raise ValueError('alignment contains an unknown sequence hash')
            identity, qcov, tcov = [float(row[field]) for field in ('fident', 'qcov', 'tcov')]
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (identity, qcov, tcov)):
                raise ValueError('alignment identity/coverage must be finite fractions')
            qlen, tlen = int(row['qlen']), int(row['tlen'])
            if qlen != lengths[q] or tlen != lengths[t]:
                raise ValueError('alignment sequence lengths disagree with prepared inputs')
            qstart, qend, tstart, tend = [int(row[field]) for field in ('qstart', 'qend', 'tstart', 'tend')]
            if not (1 <= min(qstart, qend) <= max(qstart, qend) <= qlen and 1 <= min(tstart, tend) <= max(tstart, tend) <= tlen):
                raise ValueError('alignment endpoint outside sequence bounds')
            qcovered, tcovered = abs(qend - qstart) + 1, abs(tend - tstart) + 1
            if abs(qcov - qcovered / qlen) > .0011 or abs(tcov - tcovered / tlen) > .0011:
                raise ValueError('alignment coverage disagrees with exact endpoints')
            qcov, tcov = qcovered / qlen, tcovered / tlen
            if q == t and min(identity, qcov, tcov) >= .999:
                seen_self.add(q)
            full = identity >= threshold and min(qcov, tcov) >= policy['both_sequence_coverage']
            contained = False
            if kind == 'rna' and policy['rna_containment_enabled']:
                short_cov, short_covered = (qcov, qcovered) if qlen <= tlen else (tcov, tcovered)
                contained = (identity >= policy['rna_containment_identity']
                             and short_cov >= policy['rna_containment_shorter_coverage']
                             and short_covered >= policy['rna_containment_min_aligned_nt'])
            if source_fragment_ids is not None:
                short_cov, short_covered = (qcov, qcovered) if qlen <= tlen else (tcov, tcovered)
                # This is a separately reported source-contamination guard,
                # never a change to the main RT bidirectional cluster policy.
                full = False
                contained = ((q in source_fragment_ids or t in source_fragment_ids)
                             and identity >= policy['source_RT_fragment_identity']
                             and short_cov >= policy['source_RT_fragment_shorter_coverage']
                             and short_covered >= policy['source_RT_fragment_min_aligned_aa'])
            if q != t and (full or contained):
                edges.add(tuple(sorted((q, t))))
                containment_edges += int(contained and not full)
    if seen_self != set(lengths):
        raise ValueError('alignment output is incomplete: missing full-length self matches')
    return sorted(edges), containment_edges


def sequence_clusters(lengths, edges, prefix):
    parent = {key: key for key in lengths}
    def find(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    for first, second in edges:
        parent[find(first)] = find(second)
    groups = defaultdict(list)
    for key in lengths:
        groups[find(key)].append(key)
    return {key: stable_id(prefix, sorted(group)) for group in groups.values() for key in group}


def build_clusters(directory):
    manifest = verify_prepared(directory)
    execution = json.loads((directory / 'run.json').read_text())
    if execution['prepared_sha256'] != file_hash(directory / 'prepared.json'):
        raise ValueError('alignment execution used a different preparation')
    for name, expected in execution['file_sha256'].items():
        if file_hash(directory / name) != expected:
            raise ValueError('alignment output changed')
    lengths = json.loads((directory / 'sequence_index.json').read_text())
    records = list(read_jsonl(directory / 'pairs.jsonl'))
    main_maps, near_maps, edge_counts = {}, {}, {}
    retained_edges = {}
    for kind in ('rt', 'rna'):
        path = directory / (kind + '_alignments.tsv')
        edges, containment = qualifying_edges(path, lengths[kind], kind, manifest['policy'])
        main_maps[kind] = sequence_clusters(lengths[kind], edges, kind + '_homology')
        retained_edges[kind] = edges
        near_edges, _ = qualifying_edges(path, lengths[kind], kind, manifest['policy'], near_duplicate=True)
        near_maps[kind] = sequence_clusters(lengths[kind], near_edges, kind + '_near_duplicate')
        edge_counts[kind] = {'main_edges': len(edges), 'near_duplicate_edges': len(near_edges), 'containment_only_directional_alignments': containment}
    for row in records:
        row['rt_cluster'] = main_maps['rt'][row['rt_sha256']]
        row['rna_cluster'] = main_maps['rna'][row['rna_sha256']]
    source_fragment_ids = {row['rt_sha256'] for row in records if row.get('benchmark_role') in ('prior_development', 'reserved_external_source')}
    fragment_edges, _ = qualifying_edges(directory / 'rt_alignments.tsv', lengths['rt'], 'rt', manifest['policy'], source_fragment_ids=source_fragment_ids)
    source_maps = sequence_clusters(lengths['rt'], sorted(set(retained_edges['rt']) | set(fragment_edges)), 'source_overlap_rt')
    source_records = [{**row, 'rt_cluster': source_maps[row['rt_sha256']]} for row in records]
    source_groups = components(source_records)
    restrictions, source_component_rows = {}, []
    for group in source_groups:
        subset = [records[index] for index in group]
        roles = Counter(row.get('benchmark_role', 'primary_candidate') for row in subset)
        for row in subset:
            restrictions[row['pair_id']] = {'touches_prior_development': roles['prior_development'] > 0,
                                             'touches_reserved_external': roles['reserved_external_source'] > 0}
        source_component_rows.append({'pair_ids': sorted(row['pair_id'] for row in subset), 'role_counts': dict(roles)})
    for row in records:
        row['source_overlap_audit'] = restrictions[row['pair_id']]
    groups = components(records)
    family_support = defaultdict(set)
    component_rows = []
    for group in groups:
        subset = [records[index] for index in group]
        identifier = stable_id('partner_component', sorted(row['pair_id'] for row in subset))
        for row in subset:
            row['evaluation_group'] = identifier
        counts = Counter(row.get('rna_family') for row in subset if row.get('rna_family') and row.get('benchmark_role') == 'primary_candidate')
        for family in counts:
            family_support[family].add(identifier)
        component_rows.append({'component_id': identifier, 'pair_ids': [row['pair_id'] for row in subset],
                               'n_pairs': len(subset), 'family_counts': dict(counts),
                               'source_counts': dict(Counter(row['source_release'] for row in subset)),
                               'role_counts': dict(Counter(row.get('benchmark_role', 'primary_candidate') for row in subset)),
                               'reserved_external_pairs': sum(row.get('benchmark_role') == 'reserved_external_source' for row in subset)})
    near_records = [{**row, 'rt_cluster': near_maps['rt'][row['rt_sha256']], 'rna_cluster': near_maps['rna'][row['rna_sha256']]} for row in records]
    write_jsonl(directory / 'pairs_with_clusters.jsonl', records)
    with (directory / 'cluster_map.tsv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=['pair_id', 'rt_cluster', 'rna_cluster', 'locus_cluster'], delimiter='\t')
        writer.writeheader()
        for row in records:
            writer.writerow({field: row.get(field) or '' for field in writer.fieldnames})
    report = {'policy': manifest['policy'], 'alignment_provenance_sha256': file_hash(directory / 'run.json'),
              'n_pairs': len(records), 'main_components': len(groups), 'largest_component_pairs': max(map(len, groups)),
              'near_duplicate_90pct_components': len(components(near_records)), 'edge_counts': edge_counts,
              'source_RT_fragment_guard_edges': len(fragment_edges), 'source_overlap_components': source_component_rows,
              'primary_pair_counts': {
                  'total': sum(row.get('benchmark_role') == 'primary_candidate' for row in records),
                  'touch_prior_development_train_only': sum(row.get('benchmark_role') == 'primary_candidate' and row['source_overlap_audit']['touches_prior_development'] for row in records),
                  'touch_reserved_external': sum(row.get('benchmark_role') == 'primary_candidate' and row['source_overlap_audit']['touches_reserved_external'] for row in records)},
              'reserved_external_touch_prior_development': sum(row.get('benchmark_role') == 'reserved_external_source' and row['source_overlap_audit']['touches_prior_development'] for row in records),
              'family_independent_component_support': {family: len(ids) for family, ids in sorted(family_support.items())},
              'components': sorted(component_rows, key=lambda row: (-row['n_pairs'], row['component_id'])),
              'partition_status': 'not_selected_pending_parent_review',
              'limitation': 'Threshold-defined local-alignment exclusion, not exclusion of all homologs; 90% sensitivity is weaker and separately named'}
    (directory / 'cluster_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--pairs', nargs='+', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--development-pairs', nargs='*', type=Path, default=[])
    prep.add_argument('--external-pairs', nargs='*', type=Path, default=[])
    prep.add_argument('--rna-containment', action='store_true', default=True, help='enabled: union prespecified high-identity RNA containment edges')
    execute = sub.add_parser('run')
    execute.add_argument('--directory', type=Path, required=True)
    execute.add_argument('--mmseqs', default='mmseqs')
    execute.add_argument('--threads', type=int, default=8)
    audit = sub.add_parser('audit')
    audit.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.stage == 'prepare': result = prepare(args.pairs, args.output, args.rna_containment, args.development_pairs, args.external_pairs)
    elif args.stage == 'run':
        if args.threads < 1: parser.error('positive thread count required')
        result = run(args.directory, args.mmseqs, args.threads)
    else: result = build_clusters(args.directory)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
