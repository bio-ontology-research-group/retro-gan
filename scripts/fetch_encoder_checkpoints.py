#!/usr/bin/env python3
"""Fetch official pilot encoders outside GPU allocations; verify known LFS hash."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

SOURCES = [
    ('esm2_t30_150M_UR50D-contact-regression.pt', 'https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t30_150M_UR50D-contact-regression.pt', 3431, '6a604b96722ed052eef8a094ad90b275ba2e987d406315dbed0bdc6b3c4238a7'),
    ('esm2_t30_150M_UR50D.pt', 'https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t30_150M_UR50D.pt', 592774773, '881c7176cf198ef8dec26a3c375d40eb58d0c33df95c22562ca6cc6d3f812c62'),
    ('RNA-FM_pretrained.pth', 'https://huggingface.co/cuhkaih/rnafm/resolve/main/RNA-FM_pretrained.pth', 1194424423,
     '5b5d7d87b37c291ef42c140ef9edf7aea29f255fa2a4fd435f776c52e93d5e99'),
]


def fetch(source, root):
    name, url, size, expected = source
    path = root/name
    if not path.exists():
        temporary = path.with_suffix(path.suffix+'.partial')
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as out:
            while block := response.read(8*1024*1024):
                out.write(block)
        if temporary.stat().st_size != size:
            raise ValueError('Unexpected checkpoint size: '+name)
        temporary.rename(path)
    hasher = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            hasher.update(block)
    actual = hasher.hexdigest()
    if path.stat().st_size != size or (expected and actual != expected):
        raise ValueError('Checkpoint integrity failure: '+name)
    print(name, size, actual, flush=True)
    return dict(filename=name, url=url, bytes=size, sha256=actual, publisher_sha256=expected)


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('checkpoints'))
    args=p.parse_args();args.output.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        records=list(ex.map(lambda x:fetch(x,args.output), SOURCES))
    (args.output/'manifest.json').write_text(json.dumps(records, indent=2)+'\n')


if __name__=='__main__': main()
