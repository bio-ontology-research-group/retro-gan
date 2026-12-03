import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts/hpc"))
from run_experimental_rfd4_ibex_v2 import validate_capacity


def reference(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_measured_nodes_bind_scheduler_allocation_and_actual_gpu_size(tmp_path):
    accounting = tmp_path / "sacct.txt"
    accounting.write_text("1_0|gpu4|COMPLETED|proven-node\n")
    telemetry = tmp_path / "gpu.csv"
    telemetry.write_text("name, memory.total [MiB]\nNVIDIA A100-SXM4-80GB, 81920 MiB\n")
    evidence = {"scheduler_accounting": reference(accounting),
                "nodes": {"proven-node": {"completed_job": "1_0", "telemetry": reference(telemetry)}},
                "excluded_a100_nodes": ["unproven-node"]}
    evidence_path = tmp_path / "evidence.json"
    evidence_path.write_text(json.dumps(evidence))
    plan = {"eligible_nodes": ["proven-node"], "exclude_other_a100_nodes": ["unproven-node"]}
    validate_capacity(plan, evidence_path)
    plan["eligible_nodes"].append("unproven-node")
    with pytest.raises(ValueError, match="allowlist differs"):
        validate_capacity(plan, evidence_path)
    plan["eligible_nodes"].pop()
    accounting.write_text("1_0|gpu4|COMPLETED|different-node\n")
    evidence["scheduler_accounting"] = reference(accounting)
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="wrong node"):
        validate_capacity(plan, evidence_path)
    accounting.write_text("1_0|gpu4|COMPLETED|proven-node\n")
    evidence["scheduler_accounting"] = reference(accounting)
    telemetry.write_text("name, memory.total [MiB]\nNVIDIA A100-SXM4-40GB, 40960 MiB\n")
    evidence["nodes"]["proven-node"]["telemetry"] = reference(telemetry)
    evidence_path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="No measured A100 80 GB"):
        validate_capacity(plan, evidence_path)
