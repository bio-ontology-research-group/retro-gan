#!/usr/bin/env python3
"""Allowlisted local inference bundle; plan first, build only after study completion."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HEAD_RUNS = ('association-head-full5518-v1', 'association-head-full5518-seed23', 'association-head-full5518-seed41')
GEN_VARIANTS = ('pretrained', 'protein-seed17', 'null-seed17', 'family-seed17', 'protein-shuffled-seed17')
ADAPTER_TRIALS = (
    ('generator-pilot-432059/train', '1e-04'),
    ('generator-grid-432097/runs/protein_3e5', '3e-05'),
    *((f'generator-grid-432097/runs/{condition}', lr) for condition in ('null', 'family') for lr in ('1e-04', '3e-05')),
    *((f'generator-replicates-432162/runs/{condition}-seed{seed}', '1e-04') for condition in ('protein', 'family') for seed in (23, 41)),
    *((f'generator-replicates-full5518-v1/null-seed{seed}', '1e-04') for seed in (23, 41)),
)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''): result.update(block)
    return result.hexdigest()


def safe_file(root, relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError('Bundle paths must be safe relative paths')
    source = root / path
    # Reject symlinks even when they currently point inside the repository.
    if any((root / Path(*path.parts[:i])).is_symlink() for i in range(1, len(path.parts) + 1)):
        raise ValueError('Symlinks cannot enter the bundle: ' + relative)
    return source


def artifact_paths():
    paths = set()
    def add(directory, names):
        paths.update(str(Path(directory) / name) for name in names.split())
    for run in HEAD_RUNS:
        add('outputs/' + run, 'head.pt normalization.npz metrics.json test_queries.jsonl test_scores.npz')
    add('outputs/generator-pilot-432059', 'embeddings.npz embeddings.json')
    for run, lr in ADAPTER_TRIALS:
        add('outputs/' + run, 'training.json')
        add(f'outputs/{run}/lr_{lr}', 'history.json')
        add(f'outputs/{run}/lr_{lr}/best', 'adapter_model.safetensors adapter_config.json receipt.json README.md MODEL_LICENSE.txt')
    add('outputs/generator-selections-full5518-v1', 'protein.json null.json family.json')
    add('data/benchmark/full5518_frozen_v1', 'frozen_split.json')
    add('data/benchmark/full5518_model_v1', 'model_pairs.jsonl split_manifest.json')
    add('data/benchmark/full5518_tokenized_v1', 'manifest.json tokens.jsonl')
    add('data/benchmark/buffington_external_v1', 'manifest.json independent_native_pairs.jsonl prior_overlap_diagnostic_pairs.jsonl')
    add('data/benchmark/buffington_external_tokenized_v1', 'manifest.json tokens.jsonl excluded.jsonl')
    add('data/benchmark/full5518_source_audit_v1', 'cluster_audit.json pairs_with_clusters.jsonl')
    for variant in ('pretrained',) + tuple(f'{condition}-seed{seed}' for condition in ('protein', 'null', 'family') for seed in (17, 23, 41)):
        directory = 'outputs/generator-evaluation-full5518-v1/likelihood/' + variant
        add(directory, 'metrics.json likelihoods.jsonl execution.json')
        if variant in ('pretrained', 'protein-seed17', 'null-seed17', 'family-seed17'):
            add(directory, 'recognition_queries.jsonl recognition_scores.npz')
        if variant.startswith('protein-'):
            add(directory, 'shuffled_likelihoods.jsonl')
    for variant in GEN_VARIANTS:
        add('outputs/generator-evaluation-full5518-v1/generation/' + variant,
            'execution.json generated.fasta generated.jsonl training_rnas.fasta targets.jsonl metrics.json')
    for variant in ('pretrained', 'selected'):
        directory = f'outputs/buffington-{variant}-protein-cpu-v1'
        add(directory, 'metrics.json likelihoods.jsonl recognition_queries.jsonl recognition_scores.npz')
        add(directory, 'verification.json' if variant == 'pretrained' else 'paired_vs_pretrained.json')
    add('data/results/ibex_generator_fp32_56930848', 'runtime.json')
    add('data/results/ibex_generator_fp32_56930848/likelihood', 'metrics.json likelihoods.jsonl shuffled_likelihoods.jsonl')
    add('outputs/generator-precision-audit-full5518-v1', 'summary.json paired_scores.jsonl')
    paths.update(('outputs/generator-comparisons-full5518-primary17-v1.json',
                  'outputs/generator-comparisons-full5518-allseeds-v1.json'))
    return paths


def code_paths(root):
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0')
    allowed = {'src', 'scripts', 'tests', 'configs', 'docs', 'reports'}
    roots = {'README.md', 'DESIGN.md', 'LICENSE', 'pyproject.toml', 'uv.lock', '.gitignore'}
    return {p for p in tracked if p and (p in roots or Path(p).parts[0] in allowed)
            and Path(p).suffix in ('.py', '.sh', '.sbatch', '.json', '.md', '.toml', '.tsv', '.txt', '.lock', '')}


def inventory(root, paths):
    files, missing = [], []
    for relative in sorted(paths):
        path = safe_file(root, relative)
        if not path.is_file(): missing.append(relative)
        else: files.append({'path': relative, 'bytes': path.stat().st_size, 'sha256': sha(path)})
    return files, missing


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')


def build(root, destination, files, identity, readme, references=None):
    if destination.exists(): raise ValueError('Bundle destination must not already exist')
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(destination.name + '.incomplete')
    if staging.exists(): raise ValueError('Incomplete destination exists; inspect it before retrying')
    staging.mkdir()
    for entry in files:
        source = safe_file(root, entry['path'])
        target = staging / entry['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if target.stat().st_size != entry['bytes'] or sha(target) != entry['sha256']:
            raise ValueError('File changed while packaging: ' + entry['path'])
    (staging / 'REPRODUCE.md').write_text(readme)
    write_json(staging / 'CODE_IDENTITY.json', identity)
    write_json(staging / 'LOCAL_ONLY_REFERENCES.json', references or [])
    generated, missing = inventory(staging, {'REPRODUCE.md', 'CODE_IDENTITY.json', 'LOCAL_ONLY_REFERENCES.json'})
    assert not missing
    write_json(staging / 'MANIFEST.json', {'format_version': 1, 'files': files + generated,
               'manifest_scope': 'All bundle files except MANIFEST.json itself',
               'total_bytes': sum(r['bytes'] for r in files + generated)})
    staging.rename(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, default=Path('outputs/delivery/retron-study-v1'))
    parser.add_argument('--assessment-index', type=Path, required=True,
                        help='Reviewed JSON listing required assessment files and large local-only references')
    parser.add_argument('--build', action='store_true', help='Requires complete artifacts and clean committed source')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    destination = (root / args.output).resolve()
    if not destination.is_relative_to(root / 'outputs/delivery'):
        raise ValueError('Delivery destination must be within ignored outputs/delivery')
    assessment = json.loads(args.assessment_index.read_text())
    source_paths = code_paths(root)
    allowed_assessment = {'summary.json', 'assessed_records.jsonl', 'cm_hits.jsonl',
                          'top_training_local_alignments.jsonl', 'prepared.json', 'execution.json'}
    for item in assessment['required_files']:
        p = Path(item)
        if p.parent != Path('outputs/generator-assessment-full5518-v1') or p.name not in allowed_assessment:
            raise ValueError('Unexpected assessment artifact')
    paths = artifact_paths() | source_paths | set(assessment['required_files'])
    paths.add('reports/study-results.md')
    files, missing = inventory(root, paths)
    identity = {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root).decode().strip(),
                'dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=root)),
                'code_sha256': {r['path']: r['sha256'] for r in files if r['path'] in source_paths}}
    references, missing_references = inventory(root, assessment.get('local_only_reference_paths', []))
    missing += missing_references
    plan = {'files': files, 'missing': missing, 'code': identity,
            'local_only_large_assessment_references': references,
            'total_bytes': sum(r['bytes'] for r in files), 'complete': not missing}
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination.parent / (destination.name + '.plan.json'), plan)
    if not args.build:
        print(json.dumps({'files': len(files), 'missing': len(missing), 'bytes': plan['total_bytes']})); return
    if missing or identity['dirty']:
        raise ValueError('Final bundle requires every planned result and clean committed source; inspect plan')
    # Preserve receipts byte-for-byte. The README explains historical absolute paths.
    build(root, destination, files, identity, reproduction_readme(), references)
    print(str(destination))


def reproduction_readme():
    return '''# Retron native-association and conditional RNA-region study

This is an inference and results bundle, not a biological binding validation.
Training uses predicted retron CDS and CM-matched RNA segments. External RNA
boundaries are putative native precursors. Unobserved pairs are not measured
nonbinders. Check reports/study-results.md for complete outcomes and limits.

Verify every file against MANIFEST.json (relative paths, byte sizes, SHA256).
CODE_IDENTITY.json records the committed code and the included source hashes.
Original receipts are unchanged: absolute workstation/cluster paths record the
historical run location, not a dependency on that filesystem. Resolve adapter
locations from the same relative outputs/ tree in this bundle. Never edit the
receipts to relocate a run. Optimizer states are omitted; this is not a training
resume archive. Original source genomes and private correspondence are omitted.

## Environment and checkpoint

From this directory, create a Python environment and install `pip install -e '.[generator]'`. The declared dependencies pin tokenizers, transformers and
PEFT; numerical libraries/backends used in each run are in its receipts. Different
Torch/CUDA versions can change numerical values and random generation.
Run `python scripts/fetch_rnatranslator.py` to retrieve the official checkpoint
at revision 0d8670c0b182dde128ba734dd19abc7957479b57 (166 MB model weight).
Its weight SHA256 is b88ee67eb582db1b87c9dd41c7df69af5c4868a6f9b36f2048c9444cd361ac9c.
The base checkpoint and derived adapters are CC-BY-NC-SA-2.0; retain each adapter's
MODEL_LICENSE.txt and upstream attribution. Repository code has its own LICENSE.
No foundation weights or third-party installed packages are bundled.

## Saved head inference

Create a candidate JSONL from model_pairs.jsonl using the frozen split manifest.
Then score it without training or downloading encoder weights:

```sh
python scripts/score_association_pairs.py \\
  --model-run outputs/association-head-full5518-v1 \\
  --pairs YOUR_CANDIDATES.jsonl \\
  --embeddings outputs/generator-pilot-432059/embeddings.npz \\
  --output outputs/reproduced-head
```

The cached embeddings cover the frozen model dataset. New sequences require
separately downloaded encoders; they are outside this cached-scoring bundle.
Saved test score matrices and query metrics are included for all three seeds.

## Conditional likelihood and generation

Use `python -m retro_gan.models.generator --help` for evaluation and generation.
Always load adapters against the ORIGINAL prepared training dataset at
`data/benchmark/full5518_tokenized_v1`; do not bypass its manifest checks for
external data. External inference uses the separate
`retro_gan.models.external_evaluation` module and its explicit external dataset.
Selection receipts preserve validation-only choices. All seeds and controls are
retained; seed 17 remains primary. Do not select models on saved test outputs.

Recompute the paired main likelihood comparisons without a GPU:

```sh
python -m retro_gan.evaluation.likelihood_comparison \\
  --root outputs/generator-evaluation-full5518-v1/likelihood \\
  --prepared data/benchmark/full5518_tokenized_v1 \\
  --output outputs/reproduced-comparison.json
```

Generated FASTA/JSONL, targets, training RNA FASTA and assessment summaries are
included. Large raw alignment tables may be referenced by path/hash in the
packaging plan rather than copied. Assessment software/models remain external
requirements; command receipts state their versions and inputs. The bundle
reproduces saved-model scoring, not the original genome-harvesting procedure.
'''


if __name__ == '__main__': main()
