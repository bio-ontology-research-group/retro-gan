#!/usr/bin/env python3
"""Assess existing supplementary RF3 output without invoking a predictor."""

import argparse
from collections import Counter
import json
from pathlib import Path

from run_rf3_fixed_panel_case import (
    audit_supplementary_input, case_identity, completed_execution, load, plan, sha,
    verify_ref, write,
)
from retro_gan.evaluation.joint_structure import (
    chain_residues, compare_complex, geometry_report, read_atoms, remap_chains,
    sequence_from_residues,
)


def exact_sequences(atoms, expected):
    if {key[0] for key in atoms} != set(expected):
        raise ValueError("Reference chains differ from the RF3 input")
    for chain, sequence in expected.items():
        residues = chain_residues(atoms, chain)
        if sorted(residues) != list(range(1, len(sequence) + 1)):
            raise ValueError(f"Reference positions differ from the frozen fragment: {chain}")
        if sequence_from_residues(residues, chain) != sequence:
            raise ValueError(f"Reference sequence differs from the RF3 input: {chain}")


def case_reference(row, expected):
    if row["source_kind"] == "observed_fragments":
        evidence = row["provenance"]
        if row["reference"] is not None or evidence["scope"] != "previously_exposed_observed_binary_fragments":
            raise ValueError("Unexpected observed fragment scope")
        pdb = verify_ref(evidence["binary_reference"])
        observed = verify_ref(evidence["observed_atoms"])
        verify_ref(evidence["residue_mapping"])
        pdb_atoms, _ = read_atoms(pdb)
        reference = {}
        for line in observed.read_text().splitlines():
            atom = json.loads(line)
            key = atom["canonical_chain"], atom["canonical_residue"], atom["atom"]
            if key in reference or key != (atom["chain"], atom["position"], atom["atom"]):
                raise ValueError("Invalid observed-atom mapping")
            original = pdb_atoms[key]
            if any(atom[field] != original[field] for field in ("residue", "element", "xyz")):
                raise ValueError("Observed atom differs from the frozen fragment PDB")
            reference[key] = atom
        if set(reference) != set(pdb_atoms):
            raise ValueError("Observed fragment atom mask disagrees with the frozen PDB")
        binding = {"scope": "observed_binary_fragment_accuracy_previously_exposed",
                   "observed_atoms": evidence["observed_atoms"],
                   "binary_reference": evidence["binary_reference"]}
    elif row["reference"] is not None:
        ref = row["reference"]
        if ref["scope"] != "generated_scaffold_self_consistency_only_not_experimental_accuracy":
            raise ValueError("Unexpected generated scaffold scope")
        atoms, _ = read_atoms(verify_ref(ref["structure"]))
        reference = remap_chains(atoms, ref["protein_chain"], ref["rna_chain"],
                                 ref["protein_offset"], ref["rna_offset"])
        binding = {"scope": "generated_scaffold_self_consistency", "structure": ref["structure"]}
    else:
        return None, {"scope": "prediction_geometry_only"}
    exact_sequences(reference, expected)
    return reference, binding


def verify_prediction(case, task, array_job, plan_sha, settings, output, prepared):
    execution = completed_execution(output, prepared, case["native_gate"]["prepared"]["sha256"])
    marker_path = output / "array_attempt.json"
    marker = load(marker_path)
    execution_digest = sha(output / "execution.json")
    if (marker.get("status") != "completed" or marker.get("returncode") != 0
            or marker.get("task") != task or marker.get("design_id") != case["design_id"]
            or str(marker.get("slurm_array_job_id")) != array_job
            or marker.get("slurm_job_id") != execution.get("slurm_job_id")
            or marker.get("plan_sha256") != plan_sha
            or marker.get("execution_sha256") != execution_digest
            or marker.get("command", [])[1:] != case["ledger_row"]["commands"]["predict"]
            or execution.get("settings") != settings):
        raise ValueError("Prediction is not the completed original array draw")
    name = load(case["native_gate"]["native_input"]["path"])["name"]
    target = f"predictions/{name}/{name}_model.cif"
    prediction = verify_ref({"path": str(output / target), "sha256": execution["artifact_hashes"][target]})
    return prediction, execution_digest


def run(config, output, preflight=False):
    prediction_plan = config["prediction_plan"]
    batch = plan(Path(prediction_plan["path"]), prediction_plan["sha256"])
    ledger = load(verify_ref(batch["ledger"]))
    if batch["fixed_subset_count"] != 45:
        raise ValueError("Expected the supplementary refolding cohort")
    verify_ref(ledger["generation_plan"])
    verify_ref(ledger["fragment_manifest"])
    settings = load(verify_ref(ledger["settings"]))
    terminal = []
    for task, case in enumerate(batch["cases"]):
        row = case["ledger_row"]
        prediction_root, prepared = case_identity(case)
        audit_supplementary_input(case, prepared)
        spec = load(case["native_gate"]["native_input"]["path"])
        expected = {component["chain_id"]: component["seq"] for component in spec["components"]}
        reference, binding = case_reference(row, expected)
        terminal.append((task, case, prediction_root, prepared, expected, reference, binding))
    if preflight:
        return {"fixed_denominator": 45, "verified_references": len(terminal)}

    output.mkdir(parents=True, exist_ok=False)
    results = {row["design_id"]: {"design_id": row["design_id"], "source_kind": row["source_kind"],
                                 "status": "outside_current_prediction_batch"}
               for row in ledger["cases"]}
    for task, case, prediction_root, prepared, expected, reference, binding in terminal:
        result = results[case["design_id"]]
        result["reference_scope"] = binding["scope"]
        execution_path = prediction_root / "execution.json"
        try:
            if not execution_path.exists():
                result["status"] = "prediction_missing"
                marker = prediction_root / "array_attempt.json"
                if marker.exists():
                    result["array_attempt_sha256"] = sha(marker)
                continue
            if load(execution_path).get("status") != "completed":
                result.update(status="prediction_failed_or_incomplete", execution_sha256=sha(execution_path))
                continue
            prediction, execution_digest = verify_prediction(
                case, task, str(config["prediction_array_job_id"]), prediction_plan["sha256"],
                settings, prediction_root, prepared)
            atoms, _ = read_atoms(prediction)
            atoms = remap_chains(atoms)
            geometry = geometry_report(atoms, expected)
            assessment = {"status": "assessed", "execution_sha256": execution_digest,
                          "prediction_sha256": sha(prediction), "geometry": geometry, "reference": binding}
            if reference is not None:
                exact = all(chain["exact_expected_sequence"] and chain["contiguous_from_one"]
                            for chain in geometry["chains"].values())
                comparison = compare_complex(atoms, reference)
                eligible = comparison["primary_accuracy_eligible"] and exact
                observed = case["ledger_row"]["source_kind"] == "observed_fragments"
                comparison.update(exact_input_sequence_verified=exact, full_anchor_comparison_eligible=eligible,
                                  primary_accuracy_eligible=eligible and observed)
                assessment["comparison"] = comparison
            result.update(assessment)
        except (KeyError, OSError, ValueError) as error:
            result.update(status="integrity_or_assessment_failure", error=str(error))
    report = {"status": "finished_all_planned_accounted", "fixed_denominator": 45,
              "prediction_batch_denominator": len(terminal), "prediction_plan": prediction_plan,
              "prediction_array_job_id": config["prediction_array_job_id"], "cases": list(results.values()),
              "fixed_observed_denominator": 5, "fixed_generated_denominator": 40,
              "counts": dict(Counter(result["status"] for result in results.values())),
              "reference_counts": {scope: dict(Counter(result["status"] for result in results.values()
                                                      if result.get("reference_scope") == scope))
                                   for scope in {binding["scope"] for *_, binding in terminal}}}
    write(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if sha(args.config) != args.config_sha256 or (args.output is None and not args.preflight):
        parser.error("Expected the exact assessment configuration and fresh output path")
    config = load(args.config)
    if not args.preflight and (config.get("status") != "parent_approved_supplementary_rf3_assessment"
                               or args.output != Path(config["output"])):
        parser.error("Assessment requires the approved configuration and bound output path")
    result = run(config, args.output, args.preflight)
    print(json.dumps({key: value for key, value in result.items() if key != "cases"}))
