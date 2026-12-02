#!/usr/bin/env python3
"""CPU-only Boltz import/software audit; no GPU allocation or checkpoint load."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 import torch
 import boltz.main
 import boltz.data.parse.schema
 import boltz.data.write.mmcif
 import boltz.data.write.writer
 packages=['boltz','torch','numpy','rdkit','biopython','scipy','pytorch-lightning','modelcif','gemmi','numba','torchmetrics']
 result={'status':'imports_passed','python':platform.python_version(),'packages':{n:metadata.version(n) for n in packages},'cuda_runtime':torch.version.cuda,'source_sha256':{m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in [boltz.main,boltz.data.parse.schema,boltz.data.write.mmcif,boltz.data.write.writer]},'scope':'CPU-only preparation; actual GPU memory/runtime tested separately'}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
