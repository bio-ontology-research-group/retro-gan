#!/usr/bin/env python3
"""Install the three verified pure-Python wheels into a project-only overlay.

This deliberately does not modify the shared Pixi environment. Dependencies
numpy/pandas/scikit-learn/tqdm/torch must already exist in that environment.
"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--wheels', type=Path, required=True)
p.add_argument('--target', type=Path, required=True)
p.add_argument('--manifest', type=Path, default=Path('configs/encoder_wheels.json'))
args = p.parse_args()
args.target.mkdir(parents=True, exist_ok=True)
for record in json.loads(args.manifest.read_text()):
    wheel = args.wheels/record['filename']
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError('Wheel SHA256 mismatch: '+str(wheel))
    with ZipFile(wheel) as z:
        for name in z.namelist():
            path = Path(name)
            if path.is_absolute() or '..' in path.parts or '.data' in path.parts:
                raise ValueError('Unsupported wheel layout: '+name)
        z.extractall(args.target)
    print('Installed verified overlay', wheel.name)
