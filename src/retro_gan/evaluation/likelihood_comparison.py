"""Independent paired NLL comparisons on a frozen cohort; never select a model."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from retro_gan.models.generator_data import file_sha, load_prepared, read_jsonl, write_json

IDENTITY_FIELDS = ('pairs_sha256', 'split_sha256', 'tokens_sha256', 'checkpoint_provenance_sha256')


def paired_group_interval(differences, groups, seed=17, replicates=1000):
    import numpy as np
    if len(differences) != len(groups) or not differences:
        raise ValueError('paired differences and evaluation groups must be nonempty and aligned')
    values = defaultdict(list)
    for difference, group in zip(differences, groups):
        if not math.isfinite(difference) or not group:
            raise ValueError('nonfinite difference or missing evaluation group')
        values[group].append(float(difference))
    blocks = [values[key] for key in sorted(values)]
    interval = None
    if len(blocks) >= 5:
        rng = np.random.default_rng(seed)
        means = [float(np.mean([v for i in rng.integers(len(blocks), size=len(blocks)) for v in blocks[i]]))
                 for _ in range(replicates)]
        interval = np.quantile(means, [.025, .975]).tolist()
    return {'n_pairs': len(differences), 'n_evaluation_groups': len(blocks),
            'mean_difference': float(np.mean(differences)), 'group_bootstrap_95pct': interval,
            'bootstrap_replicates': replicates, 'bootstrap_seed': seed,
            'interval_scope': 'nominal pointwise interval; no multiple-comparison adjustment'}


def aligned_scores(path, expected, condition):
    rows = read_jsonl(path)
    mapping = {}
    for row in rows:
        pair_id = row['pair_id']
        if pair_id in mapping: raise ValueError('duplicate scored pair ID')
        if pair_id not in expected: raise ValueError('unexpected scored pair ID')
        original = expected[pair_id]
        if row.get('evaluation_group') != original['evaluation_group']:
            raise ValueError('score evaluation group differs from frozen cohort')
        if row.get('condition') != condition:
            raise ValueError('score condition differs from declared comparison')
        if row.get('rna_family') != original.get('rna_family'):
            raise ValueError('score RNA-family annotation differs from frozen cohort')
        for field in ('nll', 'nll_per_nt', 'nll_per_token'):
            if isinstance(row.get(field), bool) or not isinstance(row.get(field), (int, float)) or not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError('invalid saved likelihood statistic')
        if not math.isclose(row['nll_per_nt'], row['nll'] / len(original['rna_sequence']), rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError('saved per-nucleotide NLL disagrees with frozen RNA length')
        if not math.isclose(row['nll_per_token'], row['nll'] / len(original['labels']), rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError('saved per-token NLL disagrees with frozen token length')
        mapping[pair_id] = row
    if set(mapping) != set(expected): raise ValueError('saved likelihoods do not cover the frozen score cohort exactly')
    return mapping


def compare_scores(protein, comparator, subset=False):
    if (not subset and set(protein) != set(comparator)) or not set(comparator) <= set(protein):
        raise ValueError('paired score IDs are missing or incompatible')
    differences, groups = [], []
    for pair_id in sorted(comparator):
        first, second = protein[pair_id], comparator[pair_id]
        if first['evaluation_group'] != second['evaluation_group']:
            raise ValueError('paired score groups disagree')
        differences.append(second['nll_per_nt'] - first['nll_per_nt'])
        groups.append(first['evaluation_group'])
    if not differences:
        return {'n_pairs': 0, 'n_evaluation_groups': 0, 'mean_difference': None, 'group_bootstrap_95pct': None}
    return {**paired_group_interval(differences, groups),
            'difference_definition': 'comparator_minus_protein_nll_per_nt; positive favors protein',
            'interpretation': 'conditional RNA likelihood difference, not binding affinity'}


def load_run(directory, label, seed, original_manifest, expected, receipt_path=None):
    directory = Path(directory)
    metrics = json.loads((directory / 'metrics.json').read_text())
    if metrics.get('task') != 'conditional_RNA_region_likelihood' or metrics.get('split') != 'test':
        raise ValueError('comparison requires completed frozen main test evaluations')
    condition = 'protein' if label == 'pretrained' else label
    if metrics.get('condition') != condition:
        raise ValueError('evaluation condition differs from requested model label')
    for key in IDENTITY_FIELDS:
        if not original_manifest.get(key) or metrics.get('prepared_manifest', {}).get(key) != original_manifest[key]:
            raise ValueError('evaluation dataset manifest mismatch: ' + key)
    if label == 'pretrained':
        if metrics.get('adapter') is not None: raise ValueError('pretrained baseline unexpectedly has an adapter')
        seed_source = 'pretrained_model_has_no_adaptation_seed'
    else:
        if not metrics.get('adapter') or metrics.get('adapter_training_condition') != label:
            raise ValueError('adapted model training condition missing or inconsistent')
        if metrics.get('adapter_training_seed') is not None:
            if metrics['adapter_training_seed'] != seed: raise ValueError('adaptation seed differs from declared run')
            seed_source = 'evaluation_metrics_adapter_training_seed'
        elif receipt_path:
            receipt_path = Path(receipt_path)
            if file_sha(receipt_path) != metrics.get('adapter_receipt_sha256'):
                raise ValueError('local adapter receipt hash differs from evaluation receipt')
            receipt = json.loads(receipt_path.read_text())
            if receipt.get('seed') != seed or receipt.get('condition') != label:
                raise ValueError('adapter receipt seed/condition differs from declared run')
            if any(receipt.get('prepared_manifest', {}).get(key) != original_manifest[key] for key in IDENTITY_FIELDS):
                raise ValueError('adapter receipt belongs to a different dataset')
            seed_source = 'hash_verified_local_adapter_receipt'
        else:
            raise ValueError('adaptation seed unverified; provide receipt map or metrics.adapter_training_seed')
    scores = aligned_scores(directory / 'likelihoods.jsonl', expected, condition)
    average = sum(row['nll_per_nt'] for row in scores.values()) / len(scores)
    if metrics.get('metrics', {}).get('n_pairs') != len(scores) or not math.isclose(average, metrics['metrics']['nll_per_nt'], rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError('saved score coverage/mean differs from evaluation summary')
    provenance = {'directory': str(directory), 'metrics_sha256': file_sha(directory / 'metrics.json'),
                  'likelihoods_sha256': file_sha(directory / 'likelihoods.jsonl'),
                  'seed_source': seed_source, 'mean_nll_per_nt': average,
                  'adapter_receipt_sha256': metrics.get('adapter_receipt_sha256')}
    return scores, provenance


def compare_runs(root, prepared, seeds=(17, 23, 41), primary_seed=17, receipt_map=None):
    import numpy as np
    if primary_seed != 17:
        raise ValueError('the prespecified primary adaptation seed is 17; do not choose it from test results')
    if len(seeds) != len(set(seeds)) or primary_seed not in seeds:
        raise ValueError('seed list must be unique and contain the prespecified primary seed')
    planned_seeds = (17, 23, 41)
    if not set(seeds) <= set(planned_seeds):
        raise ValueError('comparison seeds must come from the prespecified 17/23/41 panel')
    receipt_map = receipt_map or {}
    all_rows, manifest = load_prepared(prepared)
    test_rows = [row for row in all_rows if row['split'] == 'test']
    expected = {row['pair_id']: row for row in test_rows}
    if len(expected) != len(test_rows): raise ValueError('duplicate test pair IDs in frozen preparation')
    if not expected: raise ValueError('frozen preparation has no test pairs')
    shuffled_expected = {key: row for key, row in expected.items() if row.get('shuffled_input_ids') is not None}
    pretrained, baseline_provenance = load_run(Path(root) / 'pretrained', 'pretrained', None, manifest, expected)
    all_seed_results, provenance = {}, {'pretrained': baseline_provenance}
    for seed in seeds:
        models = {}
        for label in ('protein', 'null', 'family'):
            key = label + '-seed' + str(seed)
            models[label], provenance[key] = load_run(Path(root) / key, label, seed, manifest, expected, receipt_map.get(key))
        protein_dir = Path(root) / ('protein-seed' + str(seed))
        shuffled = aligned_scores(protein_dir / 'shuffled_likelihoods.jsonl', shuffled_expected, 'shuffled')
        provenance['protein-seed' + str(seed)]['shuffled_likelihoods_sha256'] = file_sha(protein_dir / 'shuffled_likelihoods.jsonl')
        all_seed_results[str(seed)] = {
            'versus_pretrained': compare_scores(models['protein'], pretrained),
            'versus_null': compare_scores(models['protein'], models['null']),
            'versus_family_oracle': compare_scores(models['protein'], models['family']),
            'RT_shuffled_condition': compare_scores(models['protein'], shuffled, subset=True),
        }
    variability = {}
    for contrast in ('versus_pretrained', 'versus_null', 'versus_family_oracle', 'RT_shuffled_condition'):
        points = [all_seed_results[str(seed)][contrast]['mean_difference'] for seed in seeds]
        finite = [point for point in points if point is not None]
        variability[contrast] = {'seed_values': dict(zip(map(str, seeds), points)),
            'mean_across_seeds': float(np.mean(finite)) if finite else None,
            'sample_SD_across_seeds': float(np.std(finite, ddof=1)) if len(finite) > 1 else None,
            'interpretation': 'descriptive seed variation on the same test pairs; no best-seed selection or pooled independence claim'}
    return {'task': 'independent_paired_main_generator_NLL_comparison',
            'report_status': 'complete_prespecified_seed_panel' if set(seeds) == set(planned_seeds) else 'interim_incomplete_seed_panel',
            'prepared_manifest_sha256': file_sha(Path(prepared) / 'manifest.json'),
            'dataset_identity': {key: manifest[key] for key in IDENTITY_FIELDS},
            'test_pairs': len(expected), 'test_evaluation_groups': len({r['evaluation_group'] for r in expected.values()}),
            'primary_seed': primary_seed, 'prespecified_seeds': list(planned_seeds),
            'included_seeds': list(seeds), 'pending_seeds': sorted(set(planned_seeds) - set(seeds)),
            'primary_comparisons': all_seed_results[str(primary_seed)], 'all_seed_comparisons': all_seed_results,
            'seed_variability': variability, 'run_provenance': provenance,
            'model_selection_performed': False, 'all_alternative_partners_unmeasured': True,
            'family_control': 'oracle RNA family, explicitly stronger than unannotated inference',
            'limitation': 'NLL improvement can reflect RNA-prior learning; assess association retrieval and conditioning separately'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Directory containing pretrained and condition-seedN evaluation directories')
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[17, 23, 41])
    parser.add_argument('--primary-seed', type=int, default=17)
    parser.add_argument('--receipt-map', type=Path, help='Optional JSON condition-seedN -> local adapter receipt path')
    args = parser.parse_args(argv)
    if args.output.exists(): raise ValueError('comparison output already exists; preserve prior report')
    receipts = json.loads(args.receipt_map.read_text()) if args.receipt_map else None
    result = compare_runs(args.root, args.prepared, args.seeds, args.primary_seed, receipts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps({'primary_seed': args.primary_seed, 'test_pairs': result['test_pairs'],
                      'comparisons': result['primary_comparisons']}, indent=2))


if __name__ == '__main__':
    main()
