#!/usr/bin/env python3
"""Compare fixed-model CPU FP32 and GPU BF16 scores; never select a model."""
import argparse
import json
import math
from pathlib import Path
import statistics

from retro_gan.evaluation.likelihood_comparison import aligned_scores, paired_group_interval
from retro_gan.models.generator_data import file_sha, load_prepared, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'reference', 'audit', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a fresh numerical-audit output directory')
    rows, manifest = load_prepared(args.prepared)
    expected = {r['pair_id']: r for r in rows if r['split'] == 'test'}
    swapped = {k: r for k, r in expected.items() if r['shuffled_input_ids'] is not None}
    metrics = [json.loads((p/'metrics.json').read_text()) for p in (args.reference, args.audit)]
    for m in metrics:
        if m['prepared_manifest'] != manifest or m['condition'] != 'protein' or m['split'] != 'test':
            raise ValueError('Audit must use the same frozen protein-conditioned test task')
        if m['evaluation_seed'] != 17 or m['adapter_training_seed'] != 17:
            raise ValueError('Audit must reuse the fixed primary seed')
    if metrics[0]['adapter_receipt_sha256'] != metrics[1]['adapter_receipt_sha256']:
        raise ValueError('Different adapters cannot constitute a precision audit')
    runtime = json.loads((args.audit.parent/'runtime.json').read_text())
    original = json.loads((args.reference/'execution.json').read_text())['runtime']
    if runtime['precision'] != 'float32' or original['precision'] != 'bfloat16_autocast':
        raise ValueError('Expected CPU FP32 versus GPU BF16 precision')
    if runtime['software'] != original['software']:
        raise ValueError('Software versions differ beyond the reviewed precision/backend change')
    scores = {}
    hashes = {}
    for label, root in [('bf16', args.reference), ('fp32', args.audit)]:
        scores[label] = {}
        hashes[label] = {}
        for kind, target, condition, filename in [
                ('native', expected, 'protein', 'likelihoods.jsonl'),
                ('swapped', swapped, 'shuffled', 'shuffled_likelihoods.jsonl')]:
            scores[label][kind] = aligned_scores(root/filename, target, condition)
            hashes[label][filename] = file_sha(root/filename)
    paired = []
    for pair_id in sorted(expected):
        r = {'pair_id': pair_id, 'evaluation_group': expected[pair_id]['evaluation_group']}
        for label in scores:
            r[label+'_native_nll_per_nt'] = scores[label]['native'][pair_id]['nll_per_nt']
            if pair_id in swapped:
                r[label+'_swapped_nll_per_nt'] = scores[label]['swapped'][pair_id]['nll_per_nt']
                r[label+'_conditioning_effect'] = r[label+'_swapped_nll_per_nt'] - r[label+'_native_nll_per_nt']
        r['fp32_minus_bf16_native'] = r['fp32_native_nll_per_nt'] - r['bf16_native_nll_per_nt']
        if pair_id in swapped:
            r['fp32_minus_bf16_effect'] = r['fp32_conditioning_effect'] - r['bf16_conditioning_effect']
        paired.append(r)
    eligible = [r for r in paired if 'fp32_minus_bf16_effect' in r]
    report = {'task': 'fixed_model_numerical_precision_and_backend_sensitivity',
        'adapter_receipt_sha256': metrics[0]['adapter_receipt_sha256'],
        'prepared_manifest': manifest, 'input_hashes': hashes,
        'reference_runtime': original, 'audit_runtime': runtime,
        'n_native_pairs': len(paired), 'n_swapped_pairs': len(eligible),
        'interpretation': 'CPU FP32 versus GPU BF16 with unchanged model, data and batch; not model tuning or a pure precision-only intervention.'}
    for label in ('bf16', 'fp32'):
        report[label+'_conditioning_effect'] = paired_group_interval(
            [r[label+'_conditioning_effect'] for r in eligible], [r['evaluation_group'] for r in eligible])
    for name, subset in [('fp32_minus_bf16_native', paired), ('fp32_minus_bf16_effect', eligible)]:
        values = [r[name] for r in subset]
        report[name] = {'mean': statistics.mean(values), 'mean_absolute': statistics.mean(map(abs, values)),
            'max_absolute': max(map(abs, values)), 'root_mean_square': math.sqrt(statistics.mean(x*x for x in values))}
    report['n_pair_effect_sign_disagreements'] = sum(
        ((r['fp32_conditioning_effect'] > 0) - (r['fp32_conditioning_effect'] < 0)) !=
        ((r['bf16_conditioning_effect'] > 0) - (r['bf16_conditioning_effect'] < 0)) for r in eligible)
    args.output.mkdir(parents=True)
    (args.output/'paired_scores.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in paired))
    write_json(args.output/'summary.json', report)
    print(json.dumps({k: v for k, v in report.items() if k.endswith('conditioning_effect') or k.startswith('n_')}))


if __name__ == '__main__':
    main()
