"""Reserve external native pairs separately from model training and prior overlap."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .candidate_pairs import file_hash, stable_id
from .schema import read_jsonl, validate_record, write_jsonl


def partition_external(records, overlap_components, main_source_ids):
    source_groups = {}
    for group in overlap_components:
        ids = set(group['pair_ids'])
        identifier = stable_id('source_overlap_component', sorted(ids))
        for pair_id in ids:
            if pair_id in source_groups: raise ValueError('source overlap component membership is not unique')
            source_groups[pair_id] = (identifier, ids)
    independent, diagnostic = [], []
    for original in records:
        if original.get('benchmark_role') != 'reserved_external_source': continue
        row = validate_record(dict(original), require_pair=True)
        identifier, group_ids = source_groups[row['pair_id']]
        overlap = sorted(main_source_ids & group_ids)
        if overlap:
            raise ValueError('reserved external source overlaps frozen primary cohort')
        prior = bool(row['source_overlap_audit']['touches_prior_development'])
        row.update(split=None, evaluation_partition='prior_development_overlap_diagnostic' if prior else 'reserved_external_independent',
                   eligible_for_main_model_training=False, source_overlap_component=identifier,
                   overlaps_frozen_primary_source_ids=overlap,
                   external_independence_scope='independent_of_recorded_development_and_frozen_primary_at_prespecified_alignment_thresholds_only',
                   external_foundation_pretraining_overlap_audited=False)
        (diagnostic if prior else independent).append(row)
    return independent, diagnostic


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clustered-source', type=Path, required=True)
    parser.add_argument('--overlap-audit', type=Path, required=True)
    parser.add_argument('--main-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    model_pairs = args.main_model / 'model_pairs.jsonl'
    model_manifest = args.main_model / 'split_manifest.json'
    frozen = json.loads(model_manifest.read_text())
    if frozen.get('status') != 'frozen' or frozen['pairs_sha256'] != file_hash(model_pairs):
        raise ValueError('main model dataset is not the hash-verified frozen dataset')
    source_ids = {source for row in read_jsonl(model_pairs) for source in row['source_pair_ids']}
    audit = json.loads(args.overlap_audit.read_text())
    independent, diagnostic = partition_external(list(read_jsonl(args.clustered_source)), audit['source_overlap_components'], source_ids)
    args.output.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output / 'independent_native_pairs.jsonl', independent)
    write_jsonl(args.output / 'prior_overlap_diagnostic_pairs.jsonl', diagnostic)
    def counts(rows):
        return {'source_rows': len(rows), 'unique_sequence_pairs': len({(r['rt_sha256'], r['rna_sha256']) for r in rows}),
                'unique_RT': len({r['rt_sha256'] for r in rows}), 'unique_RNA': len({r['rna_sha256'] for r in rows}),
                'evaluation_groups': len({r['evaluation_group'] for r in rows}),
                'source_overlap_groups': len({r['source_overlap_component'] for r in rows})}
    summary = {'independent_native': counts(independent), 'prior_overlap_diagnostic': counts(diagnostic),
               'main_model_pairs_sha256': file_hash(model_pairs), 'main_split_manifest_sha256': file_hash(model_manifest),
               'source_clustered_pairs_sha256': file_hash(args.clustered_source), 'source_overlap_audit_sha256': file_hash(args.overlap_audit),
               'policy': audit['policy'],
               'artifact_sha256': {name: file_hash(args.output / name) for name in ('independent_native_pairs.jsonl', 'prior_overlap_diagnostic_pairs.jsonl')},
               'scope': 'reserved putative native msr-msd and published RT sequences; no engineered RNA or measured binding endpoints; never main training',
               'independence_limit': 'against recorded prior development and frozen primary cohorts only; foundation-model pretraining overlap unknown'}
    (args.output / 'manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
