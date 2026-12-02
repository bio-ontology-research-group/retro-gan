"""Reserved-source RNA likelihood/retrieval with original adapter binding intact.

External putative native msr-msd sequences differ in boundary scope from the
CM-matched RNA regions used for training. No external model selection or binding
affinity interpretation is supported. Family-oracle conditioning is omitted.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from retro_gan.data.external_view import partition_external
from retro_gan.models.generator import (likelihood_retrieval, load_model, score_rows,
                                       seed_all, summarize_scores, tokenizers)
from retro_gan.models.generator_data import (RNA_ENCODING, decode_rna, file_sha,
    fresh_directory, load_prepared, read_jsonl, verify_checkpoint, write_json)


def verify_sources(external_manifest, source_audit, main_model, training_prepared):
    external = json.loads(Path(external_manifest).read_text())
    main_pairs, main_splits = Path(main_model) / 'model_pairs.jsonl', Path(main_model) / 'split_manifest.json'
    frozen = json.loads(main_splits.read_text())
    if frozen.get('status') != 'frozen' or frozen['pairs_sha256'] != file_sha(main_pairs):
        raise ValueError('main training dataset is not hash-verified and frozen')
    if external['main_model_pairs_sha256'] != file_sha(main_pairs) or external['main_split_manifest_sha256'] != file_sha(main_splits):
        raise ValueError('external source audit refers to different main training hashes')
    _, training = load_prepared(training_prepared)
    if training['pairs_sha256'] != file_sha(main_pairs) or training['split_sha256'] != file_sha(main_splits):
        raise ValueError('original training preparation does not match frozen main data')
    clustered = Path(source_audit) / 'pairs_with_clusters.jsonl'
    overlap = Path(source_audit) / 'cluster_audit.json'
    if file_sha(clustered) != external['source_clustered_pairs_sha256'] or file_sha(overlap) != external['source_overlap_audit_sha256']:
        raise ValueError('external overlap audit source hash mismatch')
    audited = json.loads(overlap.read_text())
    if audited['policy'] != external['policy']:
        raise ValueError('external overlap thresholds differ from reviewed audit')
    main_rows = read_jsonl(main_pairs)
    source_ids = {source for row in main_rows for source in row['source_pair_ids']}
    expected, _ = partition_external(read_jsonl(clustered), audited['source_overlap_components'], source_ids)
    source = Path(external_manifest).parent / 'independent_native_pairs.jsonl'
    if file_sha(source) != external['artifact_sha256']['independent_native_pairs.jsonl']:
        raise ValueError('external native-pair file hash mismatch')
    rows = read_jsonl(source)
    expected_map = {row['pair_id']: row for row in expected}
    if len(rows) != len({r['pair_id'] for r in rows}) or {r['pair_id'] for r in rows} != set(expected_map):
        raise ValueError('external independent cohort does not match source-overlap audit')
    if len(rows) != external['independent_native']['source_rows']:
        raise ValueError('external source row count differs from manifest')
    main_rt, main_rna = {r['rt_sha256'] for r in main_rows}, {r['rna_sha256'] for r in main_rows}
    for row in rows:
        reference = expected_map[row['pair_id']]
        for field in ('rt_sequence', 'rna_sequence', 'rt_sha256', 'rna_sha256', 'evidence_type',
                      'protein_scope', 'rna_scope', 'evaluation_group', 'evaluation_partition'):
            if row.get(field) != reference.get(field):
                raise ValueError('external row differs from audited source: ' + field)
        if row['rt_sha256'] in main_rt or row['rna_sha256'] in main_rna:
            raise ValueError('exact external partner overlaps frozen main cohort')
        if row.get('measurement') is not None or row['evidence_type'] != 'genomic_association':
            raise ValueError('external native diagnostic cannot contain assay measurements')
    return rows, {
        'external_manifest_sha256': file_sha(external_manifest), 'external_pairs_sha256': file_sha(source),
        'source_clustered_pairs_sha256': file_sha(clustered), 'source_overlap_audit_sha256': file_sha(overlap),
        'main_model_pairs_sha256': file_sha(main_pairs), 'main_split_manifest_sha256': file_sha(main_splits),
        'original_training_manifest_sha256': file_sha(Path(training_prepared) / 'manifest.json'),
        'original_training_tokens_sha256': training['tokens_sha256'], 'overlap_policy': external['policy'],
    }


def prepare(args):
    rows, source = verify_sources(args.external_manifest, args.source_audit, args.main_model, args.training_prepared)
    checkpoint = verify_checkpoint(args.checkpoint)
    _, training = load_prepared(args.training_prepared)
    checkpoint_sha = file_sha(args.checkpoint / 'provenance.json')
    if training['checkpoint_provenance_sha256'] != checkpoint_sha:
        raise ValueError('external tokenization checkpoint differs from original training')
    protein_tokenizer, rna_tokenizer = tokenizers(args.checkpoint)
    accepted, rejected = [], []
    for source_row in rows:
        row = dict(source_row)
        protein, rna = row['rt_sequence'], row['rna_sequence']
        reasons = []
        if set(protein) - set('ACDEFGHIKLMNPQRSTVWY') or not protein: reasons.append('unsupported_protein_alphabet')
        if set(rna) - set('ACGU') or not rna: reasons.append('unsupported_RNA_alphabet')
        if len(protein) > 1022 or len(rna) > 1022: reasons.append('shared_frozen_encoder_length_limit')
        if not reasons:
            inputs = protein_tokenizer(protein, truncation=False)['input_ids']
            labels = rna_tokenizer(rna.translate(RNA_ENCODING), truncation=False)['input_ids']
            if len(inputs) > 1024 or len(labels) > 512: reasons.append('generator_token_limit')
            if protein_tokenizer.unk_token_id in inputs or protein_tokenizer.decode(inputs, skip_special_tokens=True).replace(' ', '').upper() != protein:
                reasons.append('protein_tokenizer_round_trip')
            if rna_tokenizer.unk_token_id in labels or decode_rna(rna_tokenizer.decode(labels, skip_special_tokens=True)) != rna:
                reasons.append('RNA_tokenizer_round_trip')
        if reasons:
            rejected.append({'pair_id': row['pair_id'], 'reasons': reasons})
            continue
        row.update(input_ids=inputs, labels=labels, family_input_ids=[protein_tokenizer.eos_token_id],
                   family_condition_known=False, shuffled_input_ids=None, shuffled_rt_sha256=None)
        accepted.append(row)
    if not accepted: raise ValueError('no external pairs pass prespecified token coverage')
    output = fresh_directory(args.output)
    (output / 'tokens.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in accepted))
    (output / 'excluded.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rejected))
    manifest = {
        'task': 'reserved_external_native_RNA_source_diagnostic', **source,
        'tokens_sha256': file_sha(output / 'tokens.jsonl'), 'excluded_sha256': file_sha(output / 'excluded.jsonl'),
        'checkpoint_provenance_sha256': checkpoint_sha, 'checkpoint_revision': checkpoint['revision'],
        'n_source_pairs': len(rows), 'n_eligible_pairs': len(accepted), 'n_excluded': len(rejected),
        'unique_RT': len({r['rt_sha256'] for r in accepted}), 'unique_RNA': len({r['rna_sha256'] for r in accepted}),
        'evaluation_groups': len({r['evaluation_group'] for r in accepted}),
        'scope_shift': {'training': 'CM-matched RNA regions and predicted complete CDSs',
                        'external': 'published putative native msr-msd and supplied RT sequences; transcript/protein completeness unconfirmed'},
        'rna_scope': dict(Counter(r['rna_scope'] for r in accepted)),
        'max_protein_tokens': max(len(r['input_ids']) for r in accepted),
        'max_RNA_tokens': max(len(r['labels']) for r in accepted),
        'available_conditions': ['protein', 'null'], 'family_oracle_omitted': 'external RNA-family labels unknown',
        'truncation_performed': False, 'external_model_selection_allowed': False,
        'foundation_pretraining_overlap_audited': False,
    }
    write_json(output / 'manifest.json', manifest)
    return manifest


def verify_external_prepared(external_prepared, original_training):
    rows, manifest = load_prepared(external_prepared)
    if manifest.get('task') != 'reserved_external_native_RNA_source_diagnostic':
        raise ValueError('not a reserved external diagnostic preparation')
    _, training = load_prepared(original_training)
    if file_sha(Path(original_training) / 'manifest.json') != manifest['original_training_manifest_sha256']:
        raise ValueError('external preparation bound to a different original training manifest')
    expected = {'pairs_sha256': manifest['main_model_pairs_sha256'],
                'split_sha256': manifest['main_split_manifest_sha256'],
                'tokens_sha256': manifest['original_training_tokens_sha256'],
                'checkpoint_provenance_sha256': manifest['checkpoint_provenance_sha256']}
    if any(training.get(key) != value for key, value in expected.items()):
        raise ValueError('external diagnostic original-training binding mismatch')
    if len(rows) != manifest['n_eligible_pairs'] or len({r['pair_id'] for r in rows}) != len(rows):
        raise ValueError('external token cohort count/identity changed')
    return rows, manifest, training


def selected_adapter(selection_path, override, condition, original_training):
    selection = json.loads(Path(selection_path).read_text())
    if selection.get('test_accessed') is not False or selection.get('selection_metric') != 'validation_nll_per_nt':
        raise ValueError('external evaluation requires validation-only model selection')
    if selection['identity']['prepared_manifest'] != original_training or selection['identity']['condition'] != condition:
        raise ValueError('selected adapter preparation/condition differs from external comparison')
    selected = selection['selected']
    path = Path(override) if override is not None else Path(selected['adapter'])
    if file_sha(path / 'receipt.json') != selected['adapter_receipt_sha256']:
        raise ValueError('selected adapter receipt hash differs from validation selection')
    receipt = json.loads((path / 'receipt.json').read_text())
    if receipt.get('condition') != condition or receipt.get('prepared_manifest') != original_training:
        raise ValueError('selected adapter training provenance mismatch')
    if not math.isfinite(selected['validation_nll_per_nt']):
        raise ValueError('nonfinite validation selection metric')
    return path, {'selection_sha256': file_sha(selection_path),
                  'adapter_receipt_sha256': file_sha(path / 'receipt.json'),
                  'adapter_training_condition': receipt['condition']}


def likelihood_confidence(scores, seed=17, replicates=1000):
    import numpy as np
    groups = defaultdict(list)
    for row in scores:
        if not math.isfinite(row['nll_per_nt']): raise ValueError('nonfinite external likelihood')
        groups[row['evaluation_group']].append(row['nll_per_nt'])
    values = list(groups.values())
    if not values: raise ValueError('no external likelihoods to summarize')
    interval = None
    if len(values) >= 5:
        rng = np.random.default_rng(seed)
        means = [float(np.mean([v for i in rng.integers(len(values), size=len(values)) for v in values[i]])) for _ in range(replicates)]
        interval = np.quantile(means, [.025, .975]).tolist()
    return {'n_pairs': len(scores), 'n_evaluation_groups': len(values), 'group_bootstrap_95pct_nll_per_nt': interval,
            'bootstrap_replicates': replicates, 'bootstrap_seed': seed}


def evaluate(args):
    import torch
    torch.set_num_threads(args.threads)
    rows, external, original = verify_external_prepared(args.external_prepared, args.training_prepared)
    adapter, selection = (None, {'model': 'reviewed_pretrained_baseline'})
    if args.selection:
        adapter, selection = selected_adapter(args.selection, args.adapter, args.condition, original)
    elif not args.pretrained or args.adapter is not None:
        raise ValueError('choose pretrained baseline or a validation-selected adapter')
    output = fresh_directory(args.output)
    seed_all(args.seed)
    # Retain the ordinary training-data checks in generator.load_model. External
    # rows are supplied only to scoring; they never masquerade as training data.
    runtime = argparse.Namespace(**{**vars(args), 'prepared': args.training_prepared})
    model = load_model(runtime, adapter=adapter, train=False)
    scores = score_rows(model, rows, args.condition, runtime)
    if len(scores) != len(rows) or {r['pair_id'] for r in scores} != {r['pair_id'] for r in rows}:
        raise ValueError('external likelihood output lost or duplicated native pairs')
    (output / 'likelihoods.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in scores))
    ranking = likelihood_retrieval(model, rows, args.condition, runtime)
    result = {'task': 'reserved_external_native_association_diagnostic', 'condition': args.condition,
              'external_prepared_manifest_sha256': file_sha(args.external_prepared / 'manifest.json'),
              'original_training_manifest_sha256': file_sha(args.training_prepared / 'manifest.json'),
              'external_provenance': external, 'selected_model_provenance': selection,
              'positive_likelihood': summarize_scores(scores), 'positive_likelihood_uncertainty': likelihood_confidence(scores, args.seed),
              'recognition': ranking, 'scope_shift': external['scope_shift'],
              'family_oracle_used': False, 'external_used_for_model_selection': False,
              'binding_affinity_claim': False, 'all_alternative_partners_unmeasured': True,
              'likelihoods_sha256': file_sha(output / 'likelihoods.jsonl')}
    write_json(output / 'metrics.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    prep = stages.add_parser('prepare')
    prep.add_argument('--external-manifest', type=Path, required=True)
    prep.add_argument('--source-audit', type=Path, required=True)
    prep.add_argument('--main-model', type=Path, required=True)
    score = stages.add_parser('evaluate')
    score.add_argument('--external-prepared', type=Path, required=True)
    models = score.add_mutually_exclusive_group(required=True)
    models.add_argument('--selection', type=Path)
    models.add_argument('--pretrained', action='store_true')
    score.add_argument('--adapter', type=Path, help='Optional relocation of selected adapter; selected receipt hash must match')
    score.add_argument('--condition', choices=('protein', 'null'), default='protein')
    score.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    score.add_argument('--batch-size', type=int, default=16)
    score.add_argument('--threads', type=int, default=8)
    score.add_argument('--seed', type=int, default=17)
    for sub in (prep, score):
        sub.add_argument('--training-prepared', type=Path, required=True)
        sub.add_argument('--checkpoint', type=Path, required=True)
        sub.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.stage == 'evaluate' and min(args.batch_size, args.threads) < 1:
        parser.error('positive batch size and thread count required')
    result = prepare(args) if args.stage == 'prepare' else evaluate(args)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
