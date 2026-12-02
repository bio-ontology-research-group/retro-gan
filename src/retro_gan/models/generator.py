"""Pretrained protein-conditioned RNA-region adaptation, generation and evaluation.

All data preparation is CPU-only. Conditional likelihood measures association,
not affinity. No generation is described as a validated functional retron RNA.
"""
import argparse
import copy
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import hashlib
import math
from pathlib import Path
import random
import time
from retro_gan.models.generator_data import (
    RNA_ENCODING, decode_rna, family_representatives, file_sha, fresh_directory,
    load_prepared, read_assigned_pairs, shuffled_partners, verify_checkpoint, write_json,
)

_BASE_MODEL_CACHE = {}


def pretrained_base(checkpoint, cache=False):
    """Copy a verified immutable CPU template; never reuse an adapted model."""
    from transformers import T5ForConditionalGeneration
    import torch
    checkpoint = Path(checkpoint).resolve()
    key = (str(checkpoint), file_sha(checkpoint / 'provenance.json'))
    if cache and key in _BASE_MODEL_CACHE:
        template, signatures, rng_transitions = _BASE_MODEL_CACHE[key]
        if any((checkpoint / name).stat().st_mtime_ns != mtime or (checkpoint / name).stat().st_size != size
               for name, mtime, size in signatures):
            raise ValueError('Cached checkpoint files changed during this process')
        rng_key = hashlib.sha256(bytes(torch.get_rng_state().tolist())).hexdigest()
        if rng_key not in rng_transitions:
            # HF construction consumes RNG even though weights are loaded. Observe
            # each new seed/state once instead of silently changing LoRA initialization.
            observed = T5ForConditionalGeneration.from_pretrained(checkpoint, local_files_only=True)
            rng_transitions[rng_key] = torch.get_rng_state().clone()
            del observed
        else:
            torch.set_rng_state(rng_transitions[rng_key])
        return copy.deepcopy(template)
    manifest = verify_checkpoint(checkpoint)
    rng_key = hashlib.sha256(bytes(torch.get_rng_state().tolist())).hexdigest()
    model = T5ForConditionalGeneration.from_pretrained(checkpoint, local_files_only=True)
    if cache:
        signatures = [(r['file'], (checkpoint/r['file']).stat().st_mtime_ns,
                       (checkpoint/r['file']).stat().st_size) for r in manifest['files']]
        _BASE_MODEL_CACHE[key] = (model, signatures, {rng_key: torch.get_rng_state().clone()})
        return copy.deepcopy(model)
    return model


def tokenizers(checkpoint):
    from transformers import PreTrainedTokenizerFast
    return tuple(PreTrainedTokenizerFast.from_pretrained(
        Path(checkpoint) / (kind + '_tokenizer'), local_files_only=True)
        for kind in ('protein', 'rna'))


def prepare(args):
    manifest = verify_checkpoint(args.checkpoint)
    rows = read_assigned_pairs(args.pairs, args.splits, args.allow_inferred_regions, args.allow_exact_only_development)
    pt, rt = tokenizers(args.checkpoint)
    families, shuffled = family_representatives(rows), shuffled_partners(rows, args.seed)
    cache = {}
    def protein(seq):
        if seq is None:
            return [pt.eos_token_id]
        if seq not in cache:
            ids = pt(seq, truncation=False)['input_ids']
            decoded = pt.decode(ids, skip_special_tokens=True).replace(' ', '').upper()
            if decoded != seq or pt.unk_token_id in ids or len(ids) > args.max_protein_tokens:
                raise ValueError('Protein tokenizer round-trip/length failure; no silent truncation')
            cache[seq] = ids
        return cache[seq]
    for r in rows:
        labels = rt(r['rna_sequence'].translate(RNA_ENCODING), truncation=False)['input_ids']
        if decode_rna(rt.decode(labels, skip_special_tokens=True)) != r['rna_sequence']:
            raise ValueError('RNA tokenizer round-trip failure: ' + r['pair_id'])
        if rt.unk_token_id in labels or len(labels) > args.max_rna_tokens:
            raise ValueError('Unsupported/over-length RNA; no silent truncation')
        r.update(input_ids=protein(r['rt_sequence']), labels=labels,
                 family_input_ids=protein(families.get(str(r.get('rna_family')))),
                 family_condition_known=str(r.get('rna_family')) in families,
                 shuffled_input_ids=protein(shuffled[r['pair_id']]) if shuffled[r['pair_id']] else None,
                 shuffled_rt_sha256=None)
        if shuffled[r['pair_id']]:
            from retro_gan.evaluation.splits import digest
            r['shuffled_rt_sha256'] = digest(shuffled[r['pair_id']])
    out = fresh_directory(args.output)
    (out / 'tokens.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    write_json(out / 'manifest.json', {
        'task': 'conditional_cm_matched_or_published_RNA_region_generation',
        'pairs_sha256': file_sha(args.pairs), 'split_sha256': file_sha(args.splits),
        'tokens_sha256': file_sha(out / 'tokens.jsonl'), 'checkpoint_revision': manifest['revision'],
        'checkpoint_provenance_sha256': file_sha(args.checkpoint / 'provenance.json'),
        'license': manifest['license'], 'seed': args.seed,
        'counts': dict(Counter(r['split'] for r in rows)),
        'input_records': sum(len(r['source_pair_ids']) for r in rows),
        'exact_pair_duplicates_collapsed': sum(len(r['source_pair_ids']) - 1 for r in rows),
        'exact_only_development': args.allow_exact_only_development,
        'protein_scope': dict(Counter(r.get('protein_scope', 'unknown') for r in rows)),
        'rna_scope': dict(Counter(r.get('rna_scope', 'unknown') for r in rows)),
        'max_protein_tokens': max(len(r['input_ids']) for r in rows),
        'max_rna_tokens': max(len(r['labels']) for r in rows),
        'family_condition_coverage': {s: sum(r['family_condition_known'] for r in rows if r['split'] == s)
                                      for s in ('train', 'validation', 'test')},
        'within_family_shuffle_coverage': {s: sum(r['shuffled_input_ids'] is not None for r in rows if r['split'] == s)
                                           for s in ('train', 'validation', 'test')},
        'primary_evaluation': 'mean_per_sequence_negative_log_likelihood_per_RNA_nucleotide_including_EOS',
        'external_pretraining_overlap_audited': False,
    })
    return json.loads((out / 'manifest.json').read_text())


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(args, adapter=None, train=False, cache_base=False):
    import torch
    if getattr(args, 'prepared', None):
        _, prepared_manifest = load_prepared(args.prepared)
        if prepared_manifest.get('checkpoint_provenance_sha256') != file_sha(args.checkpoint / 'provenance.json'):
            raise ValueError('Prepared tokenization and runtime checkpoint provenance differ')
    model = pretrained_base(args.checkpoint, cache=cache_base)
    if adapter:
        from peft import PeftModel
        receipt = json.loads((Path(adapter) / 'receipt.json').read_text())
        if getattr(args, 'prepared', None):
            _, current_manifest = load_prepared(args.prepared)
            training_manifest = receipt.get('prepared_manifest', {})
            for key in ('pairs_sha256', 'split_sha256', 'tokens_sha256', 'checkpoint_provenance_sha256'):
                if not current_manifest.get(key) or training_manifest.get(key) != current_manifest[key]:
                    raise ValueError('Adapter was trained with a different/unverified prepared dataset: ' + key)
        for name, expected in receipt['files'].items():
            if file_sha(Path(adapter) / name) != expected:
                raise ValueError('Adapter integrity failure: ' + name)
        model = PeftModel.from_pretrained(model, adapter, is_trainable=train, local_files_only=True)
    elif train:
        from peft import LoraConfig, TaskType, get_peft_model
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM,
            r=8, lora_alpha=16, lora_dropout=0.1, target_modules=['q', 'v'], bias='none'))
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable; refusing silent CPU fallback')
    model.to(args.device)
    model.config.use_cache = not train
    return model


def inputs(row, condition):
    if condition == 'protein':
        return row['input_ids']
    if condition == 'null':
        return [1]
    if condition == 'family':
        return row['family_input_ids']
    if condition == 'shuffled':
        # Missing alternatives are explicit null conditions, counted in every report.
        return row['shuffled_input_ids'] or [1]
    raise ValueError('Unknown condition: ' + condition)


def batch_tensors(rows, condition, device):
    import torch
    seqs = [inputs(r, condition) for r in rows]
    ns, nt = max(map(len, seqs)), max(len(r['labels']) for r in rows)
    ids = torch.zeros((len(rows), ns), dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full((len(rows), nt), -100, dtype=torch.long)
    for i, (r, seq) in enumerate(zip(rows, seqs)):
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, :len(seq)] = 1
        labels[i, :len(r['labels'])] = torch.tensor(r['labels'])
    return {k: v.to(device) for k, v in {'input_ids': ids, 'attention_mask': mask, 'labels': labels}.items()}


def batches(rows, batch_size, rng=None):
    indices = list(range(len(rows)))
    if rng:
        rng.shuffle(indices)
    # Sort only within moderate windows; real sequence lengths control padding.
    windows = [indices[i:i + batch_size * 20] for i in range(0, len(indices), batch_size * 20)]
    result = []
    for window in windows:
        window.sort(key=lambda i: len(rows[i]['input_ids']) + len(rows[i]['labels']))
        result.extend([[rows[i] for i in window[j:j+batch_size]] for j in range(0, len(window), batch_size)])
    if rng:
        rng.shuffle(result)
    return result


def autocast(args):
    import torch
    return torch.autocast('cuda', dtype=torch.bfloat16) if args.device == 'cuda' else nullcontext()


def score_rows(model, rows, condition, args):
    import torch
    import torch.nn.functional as F
    result = []
    model.eval()
    with torch.inference_mode():
        for batch in batches(rows, args.batch_size):
            tensors = batch_tensors(batch, condition, args.device)
            with autocast(args):
                output = model(**tensors)
            loss = F.cross_entropy(output.logits.float().transpose(1, 2), tensors['labels'],
                                   ignore_index=-100, reduction='none').sum(1).cpu().tolist()
            for row, value in zip(batch, loss):
                result.append({'pair_id': row['pair_id'], 'evaluation_group': row['evaluation_group'],
                    'rna_family': row.get('rna_family'), 'nll': value,
                    'nll_per_nt': value / len(row['rna_sequence']),
                    'nll_per_token': value / len(row['labels']), 'condition': condition})
    return result


def summarize_scores(scores):
    return {'n_pairs': len(scores), **{k: sum(r[k] for r in scores) / len(scores)
            for k in ('nll', 'nll_per_nt', 'nll_per_token')}} if scores else {'n_pairs': 0}


def save_adapter(model, directory, metadata):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory, safe_serialization=True)
    (directory / 'MODEL_LICENSE.txt').write_text(
        'Derived from RNAtranslator by Sobhan Shukueian Tabrizi and collaborators.\n'
        'https://huggingface.co/SobhanShukueian/rnatranslator\n'
        'Model/adapter: CC-BY-NC-SA-2.0, https://creativecommons.org/licenses/by-nc-sa/2.0/\n'
        'This model notice does not change the project code BSD-3-Clause license.\n')
    write_json(directory / 'receipt.json', {**metadata,
        'license': 'CC-BY-NC-SA-2.0',
        'files': {p.name: file_sha(p) for p in directory.iterdir() if p.is_file() and p.name != 'receipt.json'}})


def cpu_snapshot(value):
    """Detach all tensors recursively so later optimizer updates cannot change them."""
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_snapshot(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_snapshot(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_snapshot(v) for v in value)
    return copy.deepcopy(value)


def snapshot_best(model, optimizer, rng, metadata, epoch, steps):
    import numpy as np
    import torch
    from peft import get_peft_model_state_dict
    return {'adapter': cpu_snapshot(get_peft_model_state_dict(model)), 'metadata': copy.deepcopy(metadata),
            'optimizer_and_rng': cpu_snapshot({'optimizer': optimizer.state_dict(),
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                'batch_rng': rng.getstate(), 'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                'epoch': epoch, 'steps': steps})}


def serialize_best(model, snapshot, trial):
    import torch
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(model, snapshot['adapter'])
    save_adapter(model, trial / 'best', snapshot['metadata'])
    torch.save(snapshot['optimizer_and_rng'], trial / 'optimizer.pt')


def train(args):
    import torch
    rows, manifest = load_prepared(args.prepared)
    train_rows = [r for r in rows if r['split'] == 'train']
    valid_rows = [r for r in rows if r['split'] == 'validation']
    out = fresh_directory(args.output)
    started = time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    trials = []
    for learning_rate in args.learning_rates:
        seed_all(args.seed)
        model = load_model(args, train=True, cache_base=True)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.01)
        trial = out / ('lr_' + format(learning_rate, '.0e'))
        trial.mkdir()
        best, stale, steps, history = math.inf, 0, 0, []
        best_snapshot = None
        rng = random.Random(args.seed)
        stop_pilot = False
        for epoch in range(args.epochs):
            if args.device == 'cuda':
                torch.cuda.synchronize()
            epoch_started = time.monotonic()
            model.train(); optimizer.zero_grad(set_to_none=True)
            epoch_batches = batches(train_rows, args.batch_size, rng)
            running, n = 0.0, 0
            for i, batch in enumerate(epoch_batches):
                with autocast(args):
                    loss = model(**batch_tensors(batch, args.condition, args.device)).loss
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                # Normalize the final incomplete accumulation group correctly.
                group_start = (i // args.accumulation_steps) * args.accumulation_steps
                group_size = min(args.accumulation_steps, len(epoch_batches) - group_start)
                (loss / group_size).backward()
                running += float(loss.detach()) * len(batch); n += len(batch)
                if (i+1) % args.accumulation_steps == 0 or i+1 == len(epoch_batches):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True); steps += 1
                    if args.max_steps and steps >= args.max_steps:
                        stop_pilot = True
                        break
            validation_condition = 'protein' if args.condition == 'shuffled' else args.condition
            if args.device == 'cuda':
                torch.cuda.synchronize()
            train_seconds = time.monotonic() - epoch_started
            validation_started = time.monotonic()
            metrics = summarize_scores(score_rows(model, valid_rows, validation_condition, args))
            record = dict(epoch=epoch+1, optimizer_steps=steps, train_token_cross_entropy=running/n,
                          train_seconds=train_seconds, validation_seconds=time.monotonic()-validation_started,
                          epoch_start_elapsed_seconds=epoch_started-started,
                          validation=metrics, elapsed_seconds=time.monotonic()-started)
            history.append(record)
            print(json.dumps({'lr': learning_rate, **record}), flush=True)
            if metrics['nll_per_nt'] < best:
                best, stale = metrics['nll_per_nt'], 0
                best_snapshot = snapshot_best(model, optimizer, rng, {
                    'condition': args.condition, 'seed': args.seed, 'learning_rate': learning_rate,
                    'epoch': epoch+1, 'validation': metrics, 'prepared_manifest': manifest,
                    'trainable_parameters': sum(p.numel() for p in params),
                }, epoch+1, steps)
            else:
                stale += 1
            if stale >= args.patience or stop_pilot:
                break
        if best_snapshot is None:
            raise ValueError('No finite validation checkpoint was selected')
        serialize_best(model, best_snapshot, trial)
        write_json(trial / 'history.json', history)
        trials.append({'learning_rate': learning_rate, 'validation_nll_per_nt': best,
                       'adapter': str((trial / 'best').resolve()), 'epochs': len(history), 'steps': steps,
                       'stop_reason': 'pilot_step_cap' if stop_pilot else 'validation_early_stop' if stale >= args.patience else 'maximum_epochs'})
        del model, optimizer
        if args.device == 'cuda':
            torch.cuda.empty_cache()
    winner = min(trials, key=lambda t: (t['validation_nll_per_nt'], t['learning_rate']))
    report = {'task': 'conditional_RNA_region_generation', 'selection_metric': 'validation_nll_per_nt',
              'test_scored': False, 'trials': trials, 'selected': winner, 'seed': args.seed,
              'condition': args.condition, 'elapsed_seconds': time.monotonic()-started,
              'started_utc': started_utc,
              'pilot_step_cap': args.max_steps, 'prepared_manifest': manifest,
              'torch': torch.__version__, 'device': args.device,
              'checkpoint_io': 'best_adapter_optimizer_rng_in_RAM_then_serialized_once_per_trial',
              'base_initialization': 'deepcopy_of_verified_pristine_CPU_template',
              'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    write_json(out / 'training.json', report)
    return report


def paired_bootstrap(actual, shuffled, seed=17, replicates=1000):
    """Positive difference means genuine RT has lower held-out RNA NLL."""
    import numpy as np
    by_id = {r['pair_id']: r for r in actual}
    groups = {}
    for r in shuffled:
        a = by_id[r['pair_id']]
        groups.setdefault(a['evaluation_group'], []).append(r['nll_per_nt'] - a['nll_per_nt'])
    if not groups:
        return {'n_assessable_pairs': 0, 'n_independent_groups': 0}
    values = list(groups.values())
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(replicates):
        sample = [v for i in rng.integers(0, len(values), len(values)) for v in values[i]]
        estimates.append(float(np.mean(sample)))
    return {'n_assessable_pairs': sum(map(len, values)), 'n_independent_groups': len(values),
            'shuffled_minus_actual_nll_per_nt': float(np.mean([v for vs in values for v in vs])),
            'group_bootstrap_95pct': np.quantile(estimates, [.025, .975]).tolist() if len(values) >= 5 else None,
            'interpretation': 'association-conditioning diagnostic, not measured binding specificity'}


def likelihood_retrieval(model, rows, condition, args):
    import numpy as np
    from retro_gan.evaluation.retrieval import evaluate_retrieval, query_metrics
    rt_lookup, rna_lookup = {}, {}
    rt_families, rna_families = {}, {}
    for r in rows:
        rt_lookup[r['rt_sequence']] = r
        rna_lookup[r['rna_sequence']] = r
        rt_families.setdefault(r['rt_sequence'], set()).add(r.get('rna_family'))
        rna_families.setdefault(r['rna_sequence'], set()).add(r.get('rna_family'))
    proteins, rnas = sorted(rt_lookup), sorted(rna_lookup)
    positives = {(r['rt_sequence'], r['rna_sequence']) for r in rows}
    observed = np.array([[(p, r) in positives for r in rnas] for p in proteins])
    raw = np.empty(observed.shape)
    normalized = np.empty(observed.shape)
    conditional_rows = {}
    for i, protein in enumerate(proteins):
        source = dict(rt_lookup[protein])
        if len(rt_families[protein]) > 1:
            source['family_input_ids'] = [1]
        key = tuple(inputs(source, condition))
        if key in conditional_rows:
            raw[i], normalized[i] = conditional_rows[key]
            continue
        candidates = []
        for j, rna in enumerate(rnas):
            candidate = {**source, 'labels': rna_lookup[rna]['labels'], 'rna_sequence': rna,
                         'pair_id': str(j)}
            candidates.append(candidate)
        for score in score_rows(model, candidates, condition, args):
            j = int(score['pair_id'])
            raw[i, j] = -score['nll']
            normalized[i, j] = -score['nll_per_nt']
        conditional_rows[key] = (raw[i].copy(), normalized[i].copy())
    query_records, within, counts = [], [], []
    for i, protein in enumerate(proteins):
        item = {'rt_sha256': rt_lookup[protein]['rt_sha256'],
                'evaluation_group': rt_lookup[protein]['evaluation_group'],
                'rna_families': sorted(str(f) for f in rt_families[protein] if f is not None),
                'candidate_count': len(rnas), 'raw': query_metrics(raw[i], observed[i]),
                'per_nt': query_metrics(normalized[i], observed[i])}
        known = rt_families[protein] - {None}
        if len(known) == 1:
            family = next(iter(known))
            mask = np.array([(rna_families[r] - {None}) == {family} for r in rnas])
            if mask.sum() >= 2 and observed[i, mask].any():
                item['within_family_per_nt'] = query_metrics(normalized[i, mask], observed[i, mask])
                item['within_family_candidates'] = int(mask.sum())
                within.append(item['within_family_per_nt']); counts.append(int(mask.sum()))
        query_records.append(item)
    (args.output / 'recognition_queries.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in query_records))
    np.savez_compressed(args.output / 'recognition_scores.npz', raw_log_likelihood=raw,
                        log_likelihood_per_nt=normalized, observed=observed,
                        rt_sha256=np.array([rt_lookup[p]['rt_sha256'] for p in proteins]),
                        rna_sha256=np.array([rna_lookup[r]['rna_sha256'] for r in rnas]))
    grouped = {}
    for row in query_records:
        grouped.setdefault(row['evaluation_group'], []).append(row['per_nt']['mrr'])
    confidence = None
    if len(grouped) >= 5:
        rng = np.random.default_rng(args.seed)
        values = list(grouped.values())
        estimates = [float(np.mean([v for i in rng.integers(len(values), size=len(values)) for v in values[i]]))
                     for _ in range(1000)]
        confidence = np.quantile(estimates, [.025, .975]).tolist()
    def unambiguous_family(values):
        known = values - {None}
        return str(next(iter(known))) if len(known) == 1 else None
    protein_query_families = [unambiguous_family(rt_families[p]) for p in proteins]
    rna_query_families = [unambiguous_family(rna_families[r]) for r in rnas]
    return {
        'primary': 'length_normalized_log_likelihood_per_nt',
        'n_rt_candidates': len(proteins), 'n_rna_candidates': len(rnas),
        'unique_encoder_conditions_scored': len(conditional_rows),
        'reused_identical_condition_rows': len(proteins) - len(conditional_rows),
        'rt_to_rna_per_nt': evaluate_retrieval(normalized, observed, protein_query_families),
        'rt_to_rna_raw': evaluate_retrieval(raw, observed, protein_query_families),
        'rna_to_rt_per_nt': evaluate_retrieval(normalized.T, observed.T, rna_query_families),
        'rna_to_rt_raw': evaluate_retrieval(raw.T, observed.T, rna_query_families),
        'within_family_rt_to_rna': {'n_queries': len(within), 'candidate_count_distribution': dict(Counter(counts)),
            'metrics': {k: float(np.mean([r[k] for r in within])) for k in within[0]} if within else None},
        'n_independent_query_groups': len(grouped), 'mrr_group_bootstrap_95pct': confidence,
        'all_swaps_unmeasured': True,
    }


def evaluate(args):
    rows, manifest = load_prepared(args.prepared)
    subset = [r for r in rows if r['split'] == args.split]
    out = fresh_directory(args.output)
    seed_all(args.seed)
    model = load_model(args, args.adapter)
    scores = score_rows(model, subset, args.condition, args)
    (out / 'likelihoods.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in scores))
    report = {'task': 'conditional_RNA_region_likelihood', 'split': args.split,
              'condition': args.condition, 'primary_metric': 'nll_per_nt',
              'metrics': summarize_scores(scores), 'prepared_manifest': manifest,
              'adapter': str(args.adapter) if args.adapter else None,
              'adapter_receipt_sha256': file_sha(args.adapter / 'receipt.json') if args.adapter else None,
              'adapter_training_condition': json.loads((args.adapter / 'receipt.json').read_text()).get('condition') if args.adapter else None,
              'adapter_training_seed': json.loads((args.adapter / 'receipt.json').read_text()).get('seed') if args.adapter else None,
              'evaluation_seed': args.seed,
              'family_oracle_condition': args.condition == 'family'}
    if args.condition == 'protein':
        eligible = [r for r in subset if r['shuffled_input_ids'] is not None]
        swapped = score_rows(model, eligible, 'shuffled', args)
        (out / 'shuffled_likelihoods.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in swapped))
        report['within_family_conditioning'] = paired_bootstrap(scores, swapped, args.seed)
    if args.ranking:
        report['recognition'] = likelihood_retrieval(model, subset, args.condition, args)
    write_json(out / 'metrics.json', report)
    return report


def token_validity(token_ids, unknown_id=2):
    """Do not hide invalid tokens when decoding strips special tokens."""
    content = token_ids[1:] if token_ids and token_ids[0] == 0 else token_ids
    has_eos = 1 in content
    prefix = content[:content.index(1)] if has_eos else content
    return {'eos_terminated': has_eos, 'unknown_token_before_eos': unknown_id in prefix,
            'unexpected_pad_before_eos': 0 in prefix,
            'unexpected_decoder_start': not token_ids or token_ids[0] != 0}


def generation_statistics(records, train_rnas):
    sequences = [r['rna_sequence'] for r in records]
    valid = [s for s in sequences if s and not set(s) - set('ACGU')]
    by_target, targets_by_sequence = {}, {}
    for record in records:
        if record['valid_complete']:
            by_target.setdefault(record['rt_sha256'], []).append(record['rna_sequence'])
            targets_by_sequence.setdefault(record['rna_sequence'], set()).add(record['rt_sha256'])
    return {'n_generated': len(sequences), 'n_alphabet_valid_nonempty': len(valid),
            'n_eos_terminated': sum(r['eos_terminated'] for r in records),
            'n_unknown_token_before_eos': sum(r['unknown_token_before_eos'] for r in records),
            'n_unexpected_pad_before_eos': sum(r['unexpected_pad_before_eos'] for r in records),
            'n_valid_complete': sum(r['valid_complete'] for r in records),
            'n_unique_valid': len(set(valid)), 'n_exact_training_matches': sum(s in train_rnas for s in valid),
            'mean_within_target_unique_fraction_complete': sum(len(set(v))/len(v) for v in by_target.values()) / len(by_target) if by_target else None,
            'n_complete_sequences_shared_across_targets': sum(len(v)>1 for v in targets_by_sequence.values()),
            'mean_valid_length_nt': sum(map(len, valid)) / len(valid) if valid else None,
            'mean_valid_gc_fraction': sum((s.count('G') + s.count('C')) / len(s) for s in valid) / len(valid) if valid else None,
            'binding_validated': False, 'nearest_identity_pending_external_alignment': True}


def generation_targets(rows):
    """One conditioning case with every known native partner and its provenance."""
    cases = {}
    for row in rows:
        key = (row['rt_sha256'], row.get('rna_family'))
        if key not in cases:
            cases[key] = {**row, 'known_native_RNAs': [], 'target_pair_ids': [], 'source_pair_ids': []}
        case = cases[key]
        case['known_native_RNAs'].append({k: row.get(k) for k in
            ('pair_id', 'rna_sequence', 'rna_sha256', 'source_pair_ids', 'source_support', 'provenance', 'rna_scope')})
        case['target_pair_ids'].append(row['pair_id'])
        case['source_pair_ids'].extend(row.get('source_pair_ids', [row['pair_id']]))
    for case in cases.values():
        case['source_pair_ids'] = sorted(set(case['source_pair_ids']))
        case['target_pair_ids'] = sorted(set(case['target_pair_ids']))
        case['native_partner_count'] = len({r['rna_sha256'] for r in case['known_native_RNAs']})
    return list(cases.values())


def generate(args):
    import torch
    rows, manifest = load_prepared(args.prepared)
    subset = [r for r in rows if r['split'] == args.split]
    # One conditioning case per RT/family combination, not repeated native rows.
    subset = generation_targets(subset)
    out = fresh_directory(args.output)
    seed_all(args.seed)
    model = load_model(args, args.adapter)
    model.eval()
    _, rna_tokenizer = tokenizers(args.checkpoint)
    records = []
    with torch.inference_mode():
        for batch in batches(subset, args.batch_size):
            tensor = batch_tensors(batch, args.condition, args.device)
            tensor.pop('labels')
            with autocast(args):
                generated = model.generate(**tensor, do_sample=True, temperature=1.0, top_p=0.95,
                    top_k=0, num_return_sequences=args.candidates, max_new_tokens=args.max_new_tokens,
                    repetition_penalty=1.0, encoder_repetition_penalty=1.0, use_cache=True)
            for j, output in enumerate(generated.cpu().tolist()):
                row = batch[j // args.candidates]
                decoded = rna_tokenizer.decode(output, skip_special_tokens=True)
                rna = decode_rna(decoded)
                flags = token_validity(output, rna_tokenizer.unk_token_id)
                alphabet_valid = bool(rna) and not set(rna) - set('ACGU')
                valid_complete = (alphabet_valid and flags['eos_terminated'] and
                                  not any(flags[k] for k in flags if k != 'eos_terminated'))
                records.append({'sample_id': f'{row["pair_id"]}:{args.condition}:{j % args.candidates}:{args.seed}',
                    'target_pair_id': row['pair_id'], 'rt_sha256': row['rt_sha256'], 'rna_family': row.get('rna_family'),
                    'condition': args.condition, 'seed': args.seed, 'rna_sequence': rna,
                    'conditioning_token_ids': inputs(row, args.condition),
                    'shuffled_rt_sha256': row.get('shuffled_rt_sha256') if args.condition == 'shuffled' else None,
                    'raw_decoded': decoded, 'token_ids': output, **flags,
                    'alphabet_valid': alphabet_valid, 'valid_complete': valid_complete,
                    'rna_scope': 'generated_RNA_region_not_validated_complete_precursor'})
    (out / 'generated.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    (out / 'generated.fasta').write_text(''.join(f'>generated_{i}\n{r["rna_sequence"]}\n'
        for i, r in enumerate(records) if r['alphabet_valid']))
    (out / 'targets.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in subset))
    train_rnas = {r['rna_sequence'] for r in rows if r['split'] == 'train'}
    (out / 'training_rnas.fasta').write_text(''.join(f'>training_{i}\n{s}\n' for i, s in enumerate(sorted(train_rnas))))
    report = {'task': 'conditional_RNA_region_generation', 'condition': args.condition, 'split': args.split,
              'sampling': {'temperature': 1., 'top_p': .95, 'top_k': 0, 'candidates_per_target': args.candidates,
                           'max_new_tokens': args.max_new_tokens, 'seed': args.seed},
              'statistics': generation_statistics(records, train_rnas), 'prepared_manifest': manifest,
              'adapter': str(args.adapter) if args.adapter else None,
              'adapter_receipt_sha256': file_sha(args.adapter / 'receipt.json') if args.adapter else None,
              'adapter_training_condition': json.loads((args.adapter / 'receipt.json').read_text()).get('condition') if args.adapter else None,
              'adapter_training_seed': json.loads((args.adapter / 'receipt.json').read_text()).get('seed') if args.adapter else None,
              'selection': 'none_all_outputs_preserved',
              'external_assessment': 'Run CM and nearest-training sequence alignment on generated.fasta; neither establishes binding.'}
    write_json(out / 'metrics.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    prep = stages.add_parser('prepare', help='CPU-only strict tokenization of a frozen split')
    prep.add_argument('--pairs', type=Path, required=True)
    prep.add_argument('--splits', type=Path, required=True, help='JSONL with pair_id and split; optional hashes checked')
    prep.add_argument('--allow-inferred-regions', action='store_true')
    prep.add_argument('--allow-exact-only-development', action='store_true', help='Development only; no homology-generalization claim')
    prep.add_argument('--max-protein-tokens', type=int, default=1024)
    prep.add_argument('--max-rna-tokens', type=int, default=512)
    parsers = {'prepare': prep}
    for name in ('train', 'evaluate', 'generate'):
        p = stages.add_parser(name)
        p.add_argument('--prepared', type=Path, required=True)
        p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
        p.add_argument('--batch-size', type=int, default=8)
        p.add_argument('--threads', type=int, default=4)
        p.add_argument('--condition', choices=['protein', 'null', 'family', 'shuffled'], default='protein')
        parsers[name] = p
    tr = parsers['train']
    tr.add_argument('--learning-rates', type=float, nargs='+', default=[3e-5, 1e-4])
    tr.add_argument('--epochs', type=int, default=30)
    tr.add_argument('--patience', type=int, default=3)
    tr.add_argument('--accumulation-steps', type=int, default=4)
    tr.add_argument('--max-steps', type=int, help='Finite real-work pilot cap per LR; not a final model selection run')
    for name in ('evaluate', 'generate'):
        p = parsers[name]
        p.add_argument('--adapter', type=Path)
        p.add_argument('--split', choices=['validation', 'test'], default='validation')
    parsers['evaluate'].add_argument('--ranking', action='store_true', help='Full held-out RT by RNA conditional likelihood matrix')
    parsers['generate'].add_argument('--candidates', type=int, default=16)
    parsers['generate'].add_argument('--max-new-tokens', type=int, default=512)
    for p in parsers.values():
        p.add_argument('--checkpoint', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--seed', type=int, default=17)
    args = parser.parse_args(argv)
    if args.stage != 'prepare':
        import torch
        torch.set_num_threads(args.threads)
        if args.batch_size < 1 or args.threads < 1:
            parser.error('Positive batch and thread count required')
    if args.stage == 'train' and (not 1 <= args.epochs <= 30 or args.patience < 1 or args.accumulation_steps < 1):
        parser.error('Training requires 1–30 epochs and positive patience/accumulation')
    if args.stage == 'train' and (any(lr <= 0 for lr in args.learning_rates) or (args.max_steps is not None and args.max_steps < 1)):
        parser.error('Positive learning rates and pilot step cap required')
    if args.stage == 'generate' and (args.candidates < 1 or args.max_new_tokens < 1):
        parser.error('Positive candidate count and generation length required')
    result = globals()[args.stage](args)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
