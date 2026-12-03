#!/usr/bin/env python3
"""Retain compiled autograd buffers for the unchanged per-polymer gradient audit."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys

CONFIG_SHA = '65ce3bcfd861db38d5ea4ba2496287ceec50b9f41f4a2da352098dc802120649'
WRAPPERS_SHA = '6101332cb8d6549c3e662f518a7bb4dc932c3648c622a7c9b774c5ee59bdb82e'
ADAPTER_SHA = '32dbc75089397f578dda6ac75caff1292fd59be07e059097d3532a8d0a756d48'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def retain_buffers(config):
    before = config.donated_buffer
    if not isinstance(before, bool): raise ValueError('Unexpected donated-buffer setting')
    config.donated_buffer = False
    if config.donated_buffer is not False: raise ValueError('Retained-graph runtime setting failed')
    return before


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime-receipt', type=Path, required=True)
    args, native_argv = p.parse_known_args()
    if not native_argv or native_argv[0] != 'train':
        raise ValueError('This runtime entrypoint only launches the unchanged training command')
    import torch
    import torch._functorch.config as config
    root = Path(torch.__file__).parent/'_functorch'
    if (torch.__version__ != '2.11.0+cu128' or sha(root/'config.py') != CONFIG_SHA
            or sha(root/'_aot_autograd/runtime_wrappers.py') != WRAPPERS_SHA):
        raise ValueError('Installed compiled-autograd implementation differs from reviewed source')
    module = 'retro_gan.models.experimental_rfd4_training'
    if sha(importlib.util.find_spec(module).origin) != ADAPTER_SHA:
        raise ValueError('Frozen scientific adapter changed')
    before = retain_buffers(config)
    record = {'status':'compiled_autograd_retained_graph_runtime_configured',
              'torch_version':torch.__version__, 'donated_buffer_before':before,
              'donated_buffer':config.donated_buffer, 'compiler_disabled':False,
              'objective_or_precision_changed':False, 'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
              'config_source_sha256':CONFIG_SHA,'runtime_wrappers_source_sha256':WRAPPERS_SHA,
              'scientific_adapter_sha256':ADAPTER_SHA,'runtime_entrypoint_sha256':sha(__file__),
              'native_arguments':native_argv,
              'reason':'Required both-polymer autograd audit retains the graph; installed Torch explicitly requires buffer donation disabled for that operation.'}
    with args.runtime_receipt.open('x') as f: json.dump(record,f,indent=2)
    sys.argv = [module] + native_argv
    runpy.run_module(module, run_name='__main__')


if __name__ == '__main__': main()
