#!/usr/bin/env python3
"""Bind Triton to the actual driver already loaded by the allocated GPU process."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import uuid

TRITON_DRIVER_SHA = '4ad4b4440aa4a5ee15ac2382ae78a7aa8029986c22ec2acbd072a91810e85e94'
TRITON_KNOBS_SHA = 'd84bda664f733f0547f9f4397c2dab11da1f9c58f974a840a3f1c61ea48c76fa'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mapped_driver(maps):
    candidates = set()
    for line in maps.splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) != 6 or not parts[5].startswith('/'):
            continue
        path = Path(parts[5])
        if not path.name.startswith('libcuda.so'):
            continue
        if parts[5].endswith(' (deleted)') or 'stubs' in path.parts:
            raise ValueError('Deleted or stub CUDA driver mapping is forbidden')
        actual = path.resolve(strict=True)
        if not actual.is_file() or 'stubs' in actual.parts or not actual.name.startswith('libcuda.so'):
            raise ValueError('Mapped CUDA driver does not resolve to a real library')
        candidates.add(actual)
    if len(candidates) != 1:
        raise ValueError('Exactly one real mapped CUDA driver required, found ' + str(len(candidates)))
    return candidates.pop()


def create_aliases(actual, directory):
    actual = Path(actual).resolve(strict=True)
    directory.mkdir(parents=True, exist_ok=False)
    aliases = []
    for name in ['libcuda.so.1', 'libcuda.so']:
        path = directory/name; path.symlink_to(actual)
        if not path.is_symlink() or path.resolve(strict=True) != actual:
            raise ValueError('Job-local CUDA alias does not bind the loaded driver')
        aliases.append(str(path))
    return aliases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-updates', type=int, choices=[25,200], default=25)
    args = p.parse_args()
    directory = args.directory.resolve()
    if Path(os.environ.get('TRITON_LIBCUDA_PATH', '')).resolve() != directory:
        raise ValueError('Training must inherit the same explicit Triton driver directory')
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError('Exactly one allocated GPU required')
    torch.cuda.init(); gpu = torch.cuda.get_device_properties(0)
    if 'H200' not in gpu.name or gpu.total_memory < 140_000_000_000 or not torch.cuda.is_bf16_supported():
        raise ValueError('Reviewed H200 resource requirement failed')
    actual = mapped_driver(Path('/proc/self/maps').read_text())
    driver = ctypes.CDLL(str(actual))
    driver.cuInit.argtypes = [ctypes.c_uint]; driver.cuInit.restype = ctypes.c_int
    init = driver.cuInit(0)
    if init != 0:
        raise ValueError('Loaded library fails actual cuInit: ' + str(init))
    version = ctypes.c_int()
    driver.cuDriverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
    driver.cuDriverGetVersion.restype = ctypes.c_int
    if driver.cuDriverGetVersion(ctypes.byref(version)) != 0 or version.value <= 0:
        raise ValueError('Actual CUDA driver version query failed')
    aliases = create_aliases(actual, directory)
    import triton
    import triton.knobs as knobs
    import triton.backends.nvidia.driver as triton_driver
    if sha(triton_driver.__file__) != TRITON_DRIVER_SHA or sha(knobs.__file__) != TRITON_KNOBS_SHA:
        raise ValueError('Installed Triton discovery implementation differs from reviewed source')
    discovered = triton_driver.libcuda_dirs()
    if discovered != [str(directory)]:
        raise ValueError('Triton did not use the explicit real-driver directory')
    # Exercises the failing native extension compilation/loading path, not a model or optimizer.
    triton_driver.CudaUtils()
    identifier = 'GPU-' + str(uuid.UUID(str(gpu.uuid).removeprefix('GPU-')))
    result = {'status': 'actual_driver_discovery_and_native_CudaUtils_compile_passed',
              'GPU_name': gpu.name, 'GPU_total_bytes': gpu.total_memory, 'GPU_UUID': identifier,
              'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'max_updates': args.max_updates,
              'loaded_driver_path': str(actual), 'loaded_driver_sha256': sha(actual),
              'cuInit_result': init, 'CUDA_driver_version': version.value,
              'TRITON_LIBCUDA_PATH': str(directory), 'job_local_aliases': aliases,
              'Triton_version': triton.__version__, 'Triton_driver_sha256': TRITON_DRIVER_SHA,
              'Triton_knobs_sha256': TRITON_KNOBS_SHA, 'native_CudaUtils_compilation_passed': True,
              'compiler_disabled': False, 'system_library_modified': False,
              'scientific_model_or_optimizer_called': False,
              'implementation_sha256': sha(__file__)}
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2)
    print(identifier)


if __name__ == '__main__':
    main()
