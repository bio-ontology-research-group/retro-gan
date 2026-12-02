"""CPU-only import/configuration check; no inference or CUDA allocation."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--source", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
import torch
import atomworks
import rfd3na
from rfd3na.run_inference import run_inference
from hydra import compose, initialize_config_dir
config_path = Path(rfd3na.__file__).parent / "configs"
if not config_path.exists():
    config_path = a.source / "models/rfd3na/configs"
with initialize_config_dir(config_dir=str(config_path.resolve()), version_base="1.3"):
    cfg = compose(config_name="inference", overrides=["inference_engine=rfdiffusion3"])
versions = {x: importlib.metadata.version(x) for x in ["torch", "atomworks", "rc-foundry", "lightning", "biotite"]}
assert versions["torch"] == "2.11.0+cu128", versions
assert versions["atomworks"] == "3.0.2", versions
receipt = {"python": platform.python_version(), "versions": versions,
           "torch_cuda_build": torch.version.cuda, "cuda_initialized": torch.cuda.is_initialized(),
           "source_revision": subprocess.check_output(["git", "-C", str(a.source), "rev-parse", "HEAD"], text=True).strip(),
           "license_sha256": hashlib.sha256((a.source / "LICENSE.md").read_bytes()).hexdigest(),
           "config_composed": True, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
a.output.write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt), flush=True)
