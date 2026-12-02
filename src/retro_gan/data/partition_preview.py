"""Propose, but do not freeze, a family-aware partition of audited primary loci."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from .candidate_pairs import file_hash
from .schema import read_jsonl, write_jsonl
from retro_gan.evaluation.splits import audit_split


def model_keys(rows):
    pairs = defaultdict(set)
    for row in rows:
        pairs[row['rt_sha256'], row['rna_sha256']].add(row.get('rna_family'))
    return {key: next(iter(families)) if len(families) == 1 else None for key, families in pairs.items()}


def partition_summary(rows):
    pairs = model_keys(rows)
    families = Counter(family for family in pairs.values() if family)
    rts, rnas = defaultdict(set), defaultdict(set)
    for (rt, rna), family in pairs.items():
        rts[rt].add(family); rnas[rna].add(family)
    family_rnas = Counter(next(iter(f)) for f in rnas.values() if len(f) == 1 and None not in f)
    return {'locus_rows': len(rows), 'unique_model_pairs': len(pairs),
            'unique_RT': len(rts), 'unique_RNA': len(rnas),
            'independent_groups': len({r['evaluation_group'] for r in rows}),
            'family_model_pair_counts': dict(sorted(families.items())),
            'within_family_assessable_RT_queries': sum(len(f) == 1 and None not in f and family_rnas[next(iter(f))] >= 2 for f in rts.values()),
            'families_with_at_least_two_candidate_RNAs': {f: n for f, n in sorted(family_rnas.items()) if n >= 2}}


def propose(records, seed=17, token_exclusions=None):
    tokenizer_audit_supplied = token_exclusions is not None
    token_exclusions = token_exclusions or {}
    retained, excluded = [], []
    primary = [r for r in records if r.get('benchmark_role') == 'primary_candidate']
    for row in primary:
        reasons = []
        if row['source_overlap_audit']['touches_reserved_external']: reasons.append('reserved_external_source_overlap')
        if len(row['rt_sequence']) > 1022: reasons.append('RT_exceeds_1022_residues')
        if len(row['rna_sequence']) > 1022: reasons.append('RNA_exceeds_1022_nucleotides')
        if row['pair_id'] in token_exclusions: reasons.append('RNAtranslator_tokenizer_coverage:' + str(token_exclusions[row['pair_id']]))
        if reasons: excluded.append({**row, 'primary_exclusion_reasons': reasons})
        else: retained.append(row)
    if not retained: raise ValueError('no eligible primary pairs')
    groups = defaultdict(list)
    for row in retained:
        if not row.get('evaluation_group'): raise ValueError('missing audited evaluation group')
        groups[row['evaluation_group']].append(row)
    weights = {g: len(model_keys(rows)) for g, rows in groups.items()}
    family_counts = {g: Counter(f for f in model_keys(rows).values() if f) for g, rows in groups.items()}
    family_groups = defaultdict(set)
    for group, counts in family_counts.items():
        for family in counts: family_groups[family].add(group)
    forced = {g for g, rows in groups.items() if any(r['source_overlap_audit']['touches_prior_development'] for r in rows)}
    assigned = {g: 'train' for g in forced}
    labels, fractions = ('train', 'validation', 'test'), (.7, .15, .15)
    targets = dict(zip(labels, [sum(weights.values()) * f for f in fractions]))
    family_totals = sum(family_counts.values(), Counter())
    rng = random.Random(seed)
    tie_order = sorted(groups); rng.shuffle(tie_order)
    tie = {g: n for n, g in enumerate(tie_order)}
    constraints = []

    def covered(family, label):
        return any(assigned.get(g) == label for g in family_groups[family])

    # Every represented family gets a training anchor. Validation/test family
    # anchors require three components and two components not forced to train.
    for family in sorted(family_groups, key=lambda f: (len(family_groups[f]), f)):
        if not covered(family, 'train'):
            choices = family_groups[family] - assigned.keys()
            if choices:
                chosen = min(choices, key=lambda g: (weights[g], tie[g]))
                assigned[chosen] = 'train'
    for family in sorted(family_groups, key=lambda f: (len(family_groups[f] - forced), f)):
        eligible = len(family_groups[family]) >= 3 and len(family_groups[family] - forced) >= 2
        if not eligible:
            constraints.append({'family': family, 'coverage_goal': 'train_only_required',
                                'reason': 'fewer_than_three_groups_or_fewer_than_two_not_forced_train'})
            continue
        for label in ('validation', 'test'):
            if not covered(family, label):
                choices = family_groups[family] - assigned.keys()
                if choices:
                    chosen = min(choices, key=lambda g: (weights[g], tie[g]))
                    assigned[chosen] = label
        constraints.append({'family': family, 'coverage_goal': 'train_validation_test',
                            'achieved': all(covered(family, label) for label in labels)})

    sizes = Counter()
    family_sizes = {label: Counter() for label in labels}
    for group, label in assigned.items():
        sizes[label] += weights[group]
        family_sizes[label].update(family_counts[group])
    remaining = sorted(set(groups) - assigned.keys(), key=lambda g: (-weights[g], tie[g]))
    for group in remaining:
        def cost(label):
            target = max(1.0, targets[label])
            delta = ((sizes[label] + weights[group] - target) ** 2 - (sizes[label] - target) ** 2) / target
            fraction = fractions[labels.index(label)]
            for family, number in family_counts[group].items():
                ft = max(1.0, family_totals[family] * fraction)
                before = family_sizes[label][family]
                delta += .25 * ((before + number - ft) ** 2 - (before - ft) ** 2) / ft
            return delta
        label = min(labels, key=cost)
        assigned[group] = label
        sizes[label] += weights[group]
        family_sizes[label].update(family_counts[group])
    assignments = {row['pair_id']: {'split': assigned[row['evaluation_group']], **{field: row[field] for field in
                                  ('rt_sha256', 'rna_sha256', 'rt_cluster', 'rna_cluster', 'locus_cluster', 'evaluation_group')}} for row in retained}
    audit_split(retained, [assignments[r['pair_id']]['split'] for r in retained])
    if any(assigned[g] != 'train' for g in forced): raise AssertionError('development-overlap group escaped training')
    split_reports = {label: partition_summary([r for r in retained if assigned[r['evaluation_group']] == label]) for label in labels}
    report = {'status': 'proposed_not_frozen', 'seed': seed, 'target_fractions': dict(zip(labels, fractions)),
              'objective': 'unique model-pair proportions plus family balance; train family anchors; feasible three-way family anchors',
              'primary_input_locus_rows': len(primary), 'retained_locus_rows': len(retained), 'excluded_locus_rows': len(excluded),
              'excluded_reasons': dict(Counter(reason for row in excluded for reason in row['primary_exclusion_reasons'])),
              'primary_lengths': {'max_RT_residues': max(len(r['rt_sequence']) for r in primary), 'max_RNA_nucleotides': max(len(r['rna_sequence']) for r in primary),
                                  'RT_over_1022': sum(len(r['rt_sequence']) > 1022 for r in primary), 'RNA_over_1022': sum(len(r['rna_sequence']) > 1022 for r in primary)},
              'forced_train_groups': len(forced), 'forced_train_locus_rows': sum(len(groups[g]) for g in forced),
              'family_coverage_constraints': constraints, 'splits': split_reports,
              'tokenizer_audit_supplied': tokenizer_audit_supplied,
              'interpretation': 'Primary SPIRE only; prior-development overlaps train-only; reserved-external overlaps withheld; no partition frozen'}
    return retained, excluded, assignments, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=17)
    coverage = parser.add_mutually_exclusive_group()
    coverage.add_argument('--token-exclusions', type=Path, help='JSON mapping source pair IDs to tokenizer coverage reasons')
    coverage.add_argument('--coverage-audit', type=Path, help='Hash-bound audit_model_coverage.py coverage.json receipt')
    args = parser.parse_args(argv)
    source_records = list(read_jsonl(args.pairs))
    exclusions = json.loads(args.token_exclusions.read_text()) if args.token_exclusions else None
    if args.coverage_audit:
        receipt = json.loads(args.coverage_audit.read_text())
        preparation = json.loads((args.pairs.parent / 'prepared.json').read_text())
        if receipt['input_sha256'] not in {p['sha256'] for p in preparation['source_provenance'] if p.get('override_role') is None}:
            raise ValueError('coverage audit does not match a primary source in the homology preparation')
        eligible_path = args.coverage_audit.parent / 'eligible_pairs.jsonl'
        if file_hash(eligible_path) != receipt['eligible_sha256']:
            raise ValueError('coverage eligibility output changed')
        eligible = list(read_jsonl(eligible_path))
        rejected = list(read_jsonl(args.coverage_audit.parent / 'rejected_pairs.jsonl'))
        primary = {r['pair_id']: r for r in source_records if r.get('benchmark_role') == 'primary_candidate'}
        ids = [r['pair_id'] for r in eligible + rejected]
        if len(ids) != len(set(ids)) or set(ids) != set(primary) or len(ids) != receipt['n_input']:
            raise ValueError('coverage audit does not cover every unique primary locus')
        for row in eligible:
            if any(row[field] != primary[row['pair_id']][field] for field in ('rt_sha256', 'rna_sha256')):
                raise ValueError('coverage audit sequence identity differs from primary locus')
        exclusions = {r['pair_id']: r['reasons'] for r in rejected}
    rows, excluded, assignments, report = propose(source_records, args.seed, exclusions)
    report['tokenizer_audit_supplied'] = args.token_exclusions is not None or args.coverage_audit is not None
    args.output.mkdir(parents=True, exist_ok=False)
    selected = args.output / 'selected_loci.jsonl'
    write_jsonl(selected, rows)
    write_jsonl(args.output / 'excluded_loci.jsonl', excluded)
    manifest = {'status': 'proposed_not_frozen', 'pairs_sha256': file_hash(selected),
                'clustered_source_sha256': file_hash(args.pairs), 'seed': args.seed, 'assignments': assignments}
    if args.token_exclusions:
        manifest['token_exclusions_sha256'] = file_hash(args.token_exclusions)
    if args.coverage_audit:
        manifest['coverage_audit_sha256'] = file_hash(args.coverage_audit)
        report['coverage_audit_sha256'] = manifest['coverage_audit_sha256']
    (args.output / 'proposed_split.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (args.output / 'proposal_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
