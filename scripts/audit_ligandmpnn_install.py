#!/usr/bin/env python3
"""Verify unchanged LigandMPNN imports and CPU weights without sequence sampling."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

REVISION = '26ec57ac976ade5379920dbd43c7f97a91cf82de'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--environment-description', default='Read-only verified Boltz Torch2.5.1 runtime plus isolated parser overlay; compatibility gate only')
    args = parser.parse_args()
    source = args.source.resolve()
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain', '--untracked-files=no'], text=True)
    if revision != REVISION or dirty:
        raise ValueError('Upstream source revision or tracked files changed')
    source_manifest = json.loads((args.bundle / 'source_manifest.json').read_text())
    if source_manifest['revision'] != REVISION:
        raise ValueError('Unexpected source manifest revision')
    for relative, digest in source_manifest['files'].items():
        if sha(source / relative) != digest:
            raise ValueError('Source checksum mismatch: ' + relative)
    manifest = json.loads((args.bundle / 'manifest.json').read_text())
    checkpoint = args.bundle / manifest['checkpoint']
    if checkpoint.stat().st_size != manifest['bytes'] or sha(checkpoint) != manifest['sha256']:
        raise ValueError('Checkpoint identity changed')
    sys.path.insert(0, str(source))
    import torch
    import prody
    import run as original_run
    from model_utils import ProteinMPNN
    if Path(original_run.__file__).resolve() != source / 'run.py':
        raise ValueError('Imported a different LigandMPNN implementation')
    torch.set_num_threads(4)
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if weights['num_edges'] != 32 or weights['atom_context_num'] != 25:
        raise ValueError('Unexpected checkpoint architecture')
    model = ProteinMPNN(node_features=128, edge_features=128, hidden_dim=128,
                        num_encoder_layers=3, num_decoder_layers=3,
                        k_neighbors=32, device=torch.device('cpu'), atom_context_num=25,
                        model_type='ligand_mpnn', ligand_mpnn_use_side_chain_context=0)
    model.load_state_dict(weights['model_state_dict'], strict=True)
    model.eval()
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise ValueError('Non-finite checkpoint parameters')
    report = {'status': 'CPU_import_and_weights_verified', 'source_revision': revision,
              'source_manifest_sha256': sha(args.bundle / 'source_manifest.json'),
              'checkpoint_manifest_sha256': sha(args.bundle / 'manifest.json'),
              'checkpoint_sha256': sha(checkpoint), 'parameter_count': sum(p.numel() for p in model.parameters()),
              'checkpoint_keys': sorted(weights), 'num_edges': 32, 'atom_context_num': 25,
              'imported_original_run': str(Path(original_run.__file__).resolve()),
              'prody_module': str(Path(prody.__file__).resolve()), 'python': sys.version,
              'packages': {n: importlib.metadata.version(n) for n in
                           ['torch', 'numpy', 'ProDy', 'pyparsing', 'biopython', 'scipy', 'ml-collections', 'dm-tree']},
              'original_requirements_reproduced_exactly': False,
              'environment_scope': args.environment_description,
              'sequence_sampling_executed': False, 'benchmark_executed': False,
              'audit_script_sha256': sha(__file__)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'parameter_count': report['parameter_count']}))


if __name__ == '__main__':
    main()
