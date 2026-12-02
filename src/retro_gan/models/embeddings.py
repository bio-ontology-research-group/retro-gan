"""Frozen ESM-2 and RNA-FM extraction from explicit, pre-staged checkpoints.

No download occurs here. Local checkpoints must originate from trusted upstream
sources; their checksums and software versions are recorded. No sequences are
silently truncated or synthetically repeated to inflate GPU utilization.
"""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import re
from pathlib import Path
import time
import numpy as np
from retro_gan.models.baseline import load_pairs
from retro_gan.evaluation.splits import digest


def token_batches(sequences, max_tokens, max_length=1022):
    if max_tokens < 3:
        raise ValueError("Token budget must fit at least one sequence and special tokens")
    groups, batch, longest = [], [], 0
    for i in sorted(range(len(sequences)), key=lambda i: (len(sequences[i]), sequences[i])):
        length = len(sequences[i])+2
        if len(sequences[i]) > max_length:
            raise ValueError(f"Sequence length {len(sequences[i])} exceeds {max_length}; no truncation allowed")
        if length > max_tokens:
            raise ValueError("Token budget smaller than an input sequence")
        if batch and max(longest, length)*(len(batch)+1) > max_tokens:
            groups.append(batch)
            batch, longest = [], 0
        batch.append(i)
        longest = max(longest, length)
    if batch:
        groups.append(batch)
    return groups


def checksum(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def normalize_gpu_uuid(value):
    """Normalize CUDA's raw UUID to NVML format, refusing ambiguous identifiers."""
    text = str(value)
    if text.startswith('GPU-'):
        text = text[4:]
    if not re.fullmatch(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', text):
        raise ValueError('Malformed allocated GPU UUID: '+repr(text))
    return 'GPU-'+text.lower()


def extract(sequences, checkpoint, kind, device, max_tokens, precision, warmup_batches):
    import torch
    if not Path(checkpoint).is_file():
        raise ValueError("Checkpoint missing; pre-stage it outside GPU allocation: "+str(checkpoint))
    expected = {
        'rt': '881c7176cf198ef8dec26a3c375d40eb58d0c33df95c22562ca6cc6d3f812c62',
        'rna': '5b5d7d87b37c291ef42c140ef9edf7aea29f255fa2a4fd435f776c52e93d5e99',
    }
    actual_hash = checksum(checkpoint)
    if actual_hash != expected[kind]:
        raise ValueError('This pilot adapter accepts only the pinned official checkpoint hash for '+kind)
    # Official legacy pickles contain Namespace/configuration objects. Permit
    # full loading only after matching the exact trusted upstream artifact hash.
    model_data = torch.load(str(checkpoint), map_location='cpu', weights_only=False)
    auxiliary_hash = None
    if kind == 'rt':
        import esm
        aux = Path(checkpoint).with_name(Path(checkpoint).stem+'-contact-regression.pt')
        if not aux.is_file():
            raise ValueError('Missing pre-staged contact regression checkpoint: '+str(aux))
        auxiliary_hash = checksum(aux)
        if auxiliary_hash != '6a604b96722ed052eef8a094ad90b275ba2e987d406315dbed0bdc6b3c4238a7':
            raise ValueError('Contact regression checkpoint hash mismatch')
        regression = torch.load(str(aux), map_location='cpu', weights_only=True)
        model, alphabet = esm.pretrained.load_model_and_alphabet_core(Path(checkpoint).stem, model_data, regression)
        del regression
    else:
        import fm
        model, alphabet = fm.pretrained.load_model_and_alphabet_core(Path(checkpoint).stem, model_data, None, theme='rna')
    del model_data
    allowed_tokens = set(alphabet.standard_toks)
    invalid = sorted(set(''.join(sequences))-allowed_tokens)
    if invalid:
        raise ValueError('Input symbols unsupported by '+kind+' alphabet: '+','.join(invalid))
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    layer = model.num_layers if hasattr(model, 'num_layers') else int(model.args.layers)
    converter = alphabet.get_batch_converter()
    batches = token_batches(sequences, max_tokens)
    dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float32': torch.float32}[precision]
    autocast = lambda: torch.autocast(device_type='cuda', dtype=dtype) if device.startswith('cuda') and dtype != torch.float32 else nullcontext()
    prefix = int(getattr(alphabet, 'prepend_bos', True))
    stats, features = [], [None]*len(sequences)
    warmup_seconds = 0.
    for batch_number, indices in enumerate(batches):
        data = [(str(i), sequences[i]) for i in indices]
        _, _, tokens = converter(data)
        tokens = tokens.to(device)
        def forward():
            with torch.inference_mode(), autocast():
                return model(tokens, repr_layers=[layer], return_contacts=False)['representations'][layer]
        # One actual batch is optionally warmed up; repeats are reported and
        # excluded from useful-work throughput. They are not training data.
        if batch_number == 0:
            warmup_start = time.perf_counter()
            for _ in range(warmup_batches):
                forward()
            if device.startswith('cuda'):
                torch.cuda.synchronize()
            warmup_seconds = time.perf_counter()-warmup_start
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        start = time.perf_counter()
        representations = forward()
        lengths = torch.tensor([len(sequences[i]) for i in indices], device=device)
        positions = torch.arange(representations.shape[1], device=device)[None, :]
        mask = (positions >= prefix) & (positions < (lengths+prefix)[:, None])
        pooled = (representations.float()*mask[:, :, None]).sum(dim=1)/lengths[:, None]
        pooled_cpu = pooled.cpu().numpy()
        for j, i in enumerate(indices):
            features[i] = pooled_cpu[j]
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        seconds = time.perf_counter()-start
        stats.append({'batch': batch_number, 'sequences': len(indices),
                      'residues': sum(len(sequences[i]) for i in indices),
                      'padded_tokens': int(tokens.numel()), 'seconds': seconds})
        print(json.dumps({'kind': kind, **stats[-1]}), flush=True)
    vectors = np.stack(features)
    if not np.isfinite(vectors).all():
        raise ValueError('Nonfinite embeddings; retry float32 or bfloat16')
    result = {'kind': kind, 'checkpoint': str(checkpoint), 'checkpoint_sha256': actual_hash, 'auxiliary_checkpoint_sha256': auxiliary_hash,
              'n_sequences': len(sequences), 'embedding_dimension': vectors.shape[1],
              'layer': layer, 'pooling': 'mean_residues_excluding_special_tokens',
              'max_tokens': max_tokens, 'precision': precision, 'warmup_batches': warmup_batches,
              'warmup_seconds': warmup_seconds, 'batches': stats,
              'forward_and_pooling_seconds': sum(s['seconds'] for s in stats),
              'residues_per_second': sum(map(len, sequences))/sum(s['seconds'] for s in stats)}
    del model
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    return vectors, result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='New NPZ file; will not overwrite')
    p.add_argument('--rt-checkpoint', type=Path, required=True)
    p.add_argument('--rna-checkpoint', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--max-tokens', type=int, default=16384)
    p.add_argument('--precision', choices=['float16', 'bfloat16', 'float32'], default='float16')
    p.add_argument('--warmup-batches', type=int, default=1)
    p.add_argument('--allow-partial-proteins', action='store_true')
    args = p.parse_args(argv)
    if args.output.exists() or args.output.with_suffix('.json').exists():
        p.error('Output exists; use a new run name')
    if args.warmup_batches < 0 or args.warmup_batches > 3:
        p.error('Use 0–3 warmup batches; do not pad GPU work with synthetic repetitions')
    records, eligibility = load_pairs(args.pairs, allow_partial=args.allow_partial_proteins)
    if not records:
        p.error('No eligible paired sequences')
    # Validate all input lengths and checkpoint presence before using a GPU.
    sequences = {kind: sorted({r[kind+'_sequence'] for r in records}) for kind in ('rt', 'rna')}
    for kind in ('rt', 'rna'):
        token_batches(sequences[kind], args.max_tokens)
        if not getattr(args, kind+'_checkpoint').is_file():
            p.error(kind+' checkpoint must be staged before GPU execution')
    import torch
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA requested but unavailable')
    output = {}
    reports = {}
    for kind in ('rt', 'rna'):
        vectors, report = extract(sequences[kind], getattr(args, kind+'_checkpoint'), kind,
                                  args.device, args.max_tokens, args.precision, args.warmup_batches)
        output[kind+'_sha256'] = np.array([digest(s) for s in sequences[kind]])
        output[kind+'_embeddings'] = vectors
        reports[kind] = report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    versions = {}
    for package in ('numpy', 'torch', 'fair-esm', 'rna-fm'):
        versions[package] = importlib.metadata.version(package)
    report = {'input_sha256': checksum(args.pairs), 'eligibility': eligibility,
              'full_length_scope': 'partial_and_full_explicitly_allowed' if args.allow_partial_proteins else 'known_full_length_only',
              'device': args.device, 'device_name': torch.cuda.get_device_name() if args.device.startswith('cuda') else 'CPU',
              'models': reports, 'software': versions, 'gpu_utilization_measured': False,
              'utilization_note': 'Use external nvidia-smi per-device measurements; throughput is not utilization.',
              'pretraining_test_overlap': 'not_audited', 'output_sha256': checksum(args.output)}
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'output': str(args.output), 'unique_rt': len(sequences['rt']), 'unique_rna': len(sequences['rna'])}), flush=True)


if __name__ == '__main__':
    main()
