"""Deduplicate exact sequence pairs only after audited locus partitions are frozen."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .candidate_pairs import file_hash, stable_id
from .schema import read_jsonl, validate_record, write_jsonl
from retro_gan.evaluation.splits import audit_split


def deduplicate(records, assignments):
    ids = [row['pair_id'] for row in records]
    if len(ids) != len(set(ids)) or set(ids) != set(assignments):
        raise ValueError('frozen locus assignments must match unique source pair IDs exactly')
    labels, group_splits, groups = [], {}, defaultdict(list)
    for row in records:
        validate_record(row, require_pair=True)
        annotation = assignments[row['pair_id']]
        label = annotation['split'] if isinstance(annotation, dict) else annotation
        if label not in ('train', 'validation', 'test'):
            raise ValueError('unsupported frozen partition')
        for field in ('rt_cluster', 'rna_cluster', 'locus_cluster', 'evaluation_group'):
            if not row.get(field): raise ValueError('missing frozen ' + field)
        if isinstance(annotation, dict):
            for field in ('rt_sha256', 'rna_sha256', 'rt_cluster', 'rna_cluster', 'locus_cluster', 'evaluation_group'):
                if field in annotation and annotation[field] != row[field]:
                    raise ValueError('assignment metadata differs from clustered locus: ' + field)
        group = row['evaluation_group']
        if group in group_splits and group_splits[group] != label:
            raise ValueError('frozen evaluation group crosses partitions')
        group_splits[group] = label
        labels.append(label)
        groups[row['rt_sha256'], row['rna_sha256']].append((row, label))
    audit_split(records, labels)
    result = []
    for key, support in sorted(groups.items()):
        rows = [row for row, label in support]
        if len({label for row, label in support}) != 1:
            raise ValueError('same sequence pair crosses frozen partitions')
        for field in ('evidence_type', 'assay_endpoint', 'rt_cluster', 'rna_cluster', 'evaluation_group'):
            if len({row.get(field) for row in rows}) != 1:
                raise ValueError('incompatible exact-pair support metadata: ' + field)
        if any(row.get('measurement') is not None for row in rows):
            raise ValueError('measured endpoints require a separate replicate-aware model view')
        base = rows[0]
        families = sorted({family for row in rows for family in
                           ([row['rna_family']] if row.get('rna_family') else []) + row.get('rna_family_candidates', [])})
        rt_families = sorted({row['rt_family_id'] for row in rows if row.get('rt_family_id')})
        protein_scopes = sorted({row['protein_scope'] for row in rows})
        rna_scopes = sorted({row['rna_scope'] for row in rows})
        source_support = [{field: row.get(field) for field in
                          ('pair_id', 'source_release', 'source_record_id', 'source_url', 'provenance',
                           'protein_scope', 'rna_scope', 'rna_family', 'rt_family_id', 'locus_cluster',
                           'evaluation_group', 'gene_uid', 'genome_id', 'contig_id', 'rna_locus_id',
                           'rt_coordinates', 'rna_coordinates', 'source_archive', 'source_member',
                           'source_member_sha256', 'benchmark_role')}
                          for row in sorted(rows, key=lambda row: row['pair_id'])]
        pair_id = stable_id('model_pair', key)
        record = {**base, 'pair_id': pair_id, 'source_release': 'frozen_exact_pair_model_view',
                  'source_record_id': pair_id, 'source_pair_ids': [row['pair_id'] for row in source_support],
                  'source_locus_clusters': sorted({row['locus_cluster'] for row in rows}),
                  'source_support': source_support, 'locus_cluster': base['evaluation_group'],
                  'source_protein_scopes': protein_scopes, 'source_rna_scopes': rna_scopes,
                  'protein_scope': protein_scopes[0] if len(protein_scopes) == 1 else 'multiple_published_protein_scopes',
                  'rna_scope': rna_scopes[0] if len(rna_scopes) == 1 else 'multiple_published_RNA_scopes',
                  'full_length_known': all(row['full_length_known'] for row in rows) and protein_scopes == ['accession_full_protein'],
                  'rna_family': families[0] if len(families) == 1 else None, 'rna_family_candidates': families,
                  'rt_family_id': rt_families[0] if len(rt_families) == 1 else None, 'rt_family_candidates': rt_families,
                  'split': support[0][1], 'model_weight': 1.0, 'supporting_locus_count': len(rows),
                  'provenance': [{'source_pair_id': row['pair_id'], 'source_provenance': row['provenance']} for row in rows]}
        for field in ('gene_uid', 'genome_id', 'contig_id', 'rna_locus_id', 'rna_overlap_group',
                      'rt_coordinates', 'rna_coordinates', 'source_archive', 'source_member', 'source_member_sha256'):
            values = {json.dumps(row.get(field), sort_keys=True) for row in rows}
            record[field] = json.loads(next(iter(values))) if len(values) == 1 else None
        record['supporting_hits'] = [{**hit, 'source_pair_id': row['pair_id']} for row in rows for hit in row.get('supporting_hits', [])]
        result.append(validate_record(record, require_pair=True))
    audit_split(result, [row['split'] for row in result])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--split-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = json.loads(args.split_manifest.read_text())
    if manifest.get('status') != 'frozen':
        raise ValueError('model view requires an explicitly frozen partition, not a proposal')
    if manifest.get('pairs_sha256') != file_hash(args.pairs):
        raise ValueError('frozen source partition refers to a different pair file')
    records = list(read_jsonl(args.pairs))
    rows = deduplicate(records, manifest['assignments'])
    args.output.mkdir(parents=True, exist_ok=False)
    pairs = args.output / 'model_pairs.jsonl'
    write_jsonl(pairs, rows)
    result = {'status': 'frozen', 'pairs_sha256': file_hash(pairs), 'source_pairs_sha256': file_hash(args.pairs),
              'source_split_manifest_sha256': file_hash(args.split_manifest),
              'assignments': {row['pair_id']: {field: row[field] for field in
                              ('split', 'rt_sha256', 'rna_sha256', 'rt_cluster', 'rna_cluster', 'locus_cluster', 'evaluation_group')}
                              for row in rows},
              'source_locus_rows': len(records), 'unique_sequence_pairs': len(rows),
              'model_pair_counts': dict(Counter(row['split'] for row in rows)),
              'policy': 'loci split first; exact sequence pairs deduplicated with unit weight; all source provenance retained; family conflicts remain unknown'}
    (args.output / 'split_manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'assignments'}, indent=2))


if __name__ == '__main__':
    main()
