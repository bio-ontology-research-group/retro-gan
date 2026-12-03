#!/usr/bin/env python3
"""Materialize the ten authorized CPU inputs within the frozen 45-refold plan."""

import argparse
import hashlib
from pathlib import Path

from prepare_joint_rf3_panel import (
    SETTINGS_SHA, WORKER_SHA, commands, load, ref, relative_artifact,
    sequence_payload, sha, write,
)
from retro_gan.evaluation.joint_structure import (
    chain_residues, read_atoms, remap_chains, sequence_from_residues,
)

PLAN = Path("outputs/experimental-generation-inventory-v1/generation_plan.json")
PLAN_SHA = "766989f49b75a29699a956ad635a2e2b4607da2c25b323b53dcd30e6f16c2259"
SNAPSHOT = Path("outputs/source/rf3-fixed104-preparation-v3")
WORKER = Path("outputs/source-audit/rf3-transfer-controls-54e03bfd/scripts/run_rf3_evaluator.py")
SETTINGS = Path("configs/joint_codesign/rf3_evaluation_v1.json")
SOURCE = Path("outputs/tools/foundry-1acc43ad")
BUNDLE = Path("checkpoints/joint-codesign/rf3")
MODEL = "released_RFD3NA_with_separately_declared_approved_compute_variant"


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def checked(path, expected):
    result = ref(path)
    if result["sha256"] != expected:
        raise ValueError(f"Artifact hash mismatch: {path}")
    return result


def structure_payload(path, row):
    atoms, _ = read_atoms(path)
    mapped = remap_chains(atoms, row["protein_chain"], row["rna_chain"],
                          row["protein_residue_offset"], row["rna_residue_offset"])
    if {key[0] for key in mapped} != {"A", "B"}:
        raise ValueError(f"Expected exactly two polymers: {path}")
    for chain, prefix in (("A", "rt"), ("B", "rna")):
        residues = chain_residues(mapped, chain)
        if (sorted(residues) != list(range(1, row[prefix + "_length"] + 1))
                or sequence_from_residues(residues, chain) != row[prefix + "_sequence"]):
            raise ValueError(f"Coordinate-derived sequence mismatch: {path}, chain {chain}")
    payload, failures = sequence_payload(row)
    if failures:
        raise ValueError(f"Invalid sequence input: {path}, {failures}")
    return payload


def generated_pair(row, draw_roots):
    slug = digest(row["attempt_id"])[:20]
    candidates = [root / slug for root in draw_roots if (root / slug / "attempt.json").is_file()]
    if len(candidates) != 1:
        raise ValueError(f"Expected one original attempt: {row['attempt_id']}")
    draw = candidates[0]
    inventory = draw / "artifact_hashes.json"
    artifacts = load(inventory)
    attempt_path = draw / "attempt.json"
    attempt = load(attempt_path)
    if (not attempt["valid"] or attempt["planned_attempts_sha256"] != PLAN_SHA
            or any(attempt[key] != value for key, value in row.items())):
        raise ValueError(f"Attempt differs from frozen call: {draw}")
    execution = draw / "run/execution.json"
    structure = draw / "run/native/input_synthetic_joint_0_model_0.cif.gz"
    provenance = {"inventory": ref(inventory)}
    for key, path in (("attempt", attempt_path), ("execution", execution), ("structure", structure)):
        provenance[key] = checked(path, artifacts[str(path.relative_to(draw))])
    for key, path in (("execution_receipt", execution), ("structure", structure)):
        original = relative_artifact(attempt[key + "_path"])
        if not original.endswith(f"/{slug}/{path.relative_to(draw)}"):
            raise ValueError(f"Unexpected original artifact identity: {original}")
        checked(path, attempt[key + "_sha256"])
    run = load(execution)
    if [run[k] for k in ("exit_code", "seed", "steps", "samples", "adapted")] != [0, 17, 200, 1, False]:
        raise ValueError(f"Unexpected generation settings: {execution}")
    return structure_payload(structure, attempt), provenance, {
        "structure": provenance["structure"],
        "protein_chain": attempt["protein_chain"], "rna_chain": attempt["rna_chain"],
        "protein_offset": attempt["protein_residue_offset"], "rna_offset": attempt["rna_residue_offset"],
        "scope": "generated_scaffold_self_consistency_only_not_experimental_accuracy",
    }


def observed_pair(row, case):
    if row["chains"] != case["chains"] or case["previously_exposed"] is not True:
        raise ValueError(f"Unexpected observed fragment source: {case['case_id']}")
    sequences = {"protein_chain": "A", "rna_chain": "B",
                 "protein_residue_offset": 0, "rna_residue_offset": 0}
    for chain, prefix in zip(case["chains"], ("rt", "rna"), strict=True):
        sequences.update({prefix + "_length": row[prefix + "_length"],
                          prefix + "_sequence": chain["sequence"],
                          prefix + "_sha256": chain["sequence_sha256"]})
    for item in [case["source_coordinate"], *case["files"].values()]:
        checked(Path(item["path"]), item["sha256"])
    binary = case["files"]["input.pdb"]
    return structure_payload(Path(binary["path"]), sequences), {
        "binary_reference": binary,
        "observed_atoms": case["files"]["observed_atoms.jsonl"],
        "residue_mapping": case["files"]["residue_mapping.jsonl"],
        "original_source_assembly": case["source_coordinate"],
        "original_assembly_context": case["original_assembly_context"],
        "scope": "previously_exposed_observed_binary_fragments",
    }


def build(output, draw_roots):
    plan_ref = checked(PLAN, PLAN_SHA)
    plan = load(PLAN)
    fragments = plan["manifest"]
    checked(Path(fragments["path"]), fragments["sha256"])
    by_case = {case["case_id"]: case for case in load(fragments["path"])["cases"]}
    native = {row["design_id"]: row for row in plan["observed_controls"]}
    generated = {row["design_id"]: row for row in plan["native_calls"]
                 if row["generator"] == MODEL and row["mode"] == "joint" and row["seed"] == 17}
    rows = plan["refolding_rows"]
    ids = {row["design_id"] for row in rows}
    if (len(rows) != 45 or len(ids) != 45 or len(native) != 5 or len(generated) != 5
            or not native.keys() | generated.keys() <= ids):
        raise ValueError("Expected the five observed and five seed-17 RFD3 cases within 45 fixed cases")
    worker, settings = checked(WORKER, WORKER_SHA), checked(SETTINGS, SETTINGS_SHA)
    jobs = []
    cases = []
    for row in rows:
        identifier = row["design_id"]
        entry = dict(row, status="outside_current_CPU_preparation_scope")
        cases.append(entry)
        if identifier in generated:
            payload, provenance, reference = generated_pair(generated[identifier], draw_roots)
        elif identifier in native:
            case = native[identifier]
            payload, provenance = observed_pair(case, by_case[case["case_id"]])
            reference = None
        else:
            continue
        name = "supplementary_refold_" + digest(identifier)[:20]
        inp = output / "inputs" / (name + ".json")
        out = output / "native" / name
        jobs.append((inp, payload, entry))
        entry.update(status="ready_for_native_CPU_preparation", provenance=provenance,
                     reference=reference, commands={"prepare": commands(
                         WORKER, SETTINGS, SOURCE, BUNDLE, inp, out, name, None)["prepare"]})
    output.mkdir(parents=True, exist_ok=False)
    (output / "inputs").mkdir()
    for inp, payload, entry in jobs:
        write(inp, payload)
        entry["input"] = ref(inp)
    ledger = output / "refold_ledger.json"
    write(ledger, {"generation_plan": plan_ref, "fragment_manifest": fragments,
                   "fixed_subset_count": 45, "CPU_preparation_count": len(jobs),
                   "worker": worker, "settings": settings, "cases": cases})
    write(output / "manifest.json", {"ledger": ref(ledger), "implementation": ref(
        SNAPSHOT / "scripts/prepare_joint_rf3_panel.py")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draw-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.output, args.draw_root)
