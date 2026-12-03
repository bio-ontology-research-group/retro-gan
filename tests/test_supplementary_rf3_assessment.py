import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/hpc"))
    return importlib.import_module("assess_supplementary_rf3_panel")


@pytest.mark.parametrize("exact", [True, False])
def test_retains_fixed_denominator_and_distinguishes_reference_scope(runner, tmp_path, monkeypatch, exact):
    rows = [{"design_id": str(i), "source_kind": "observed_fragments" if i < 5 else "generated_or_derived"}
            for i in range(45)]
    cases = [{"design_id": str(i), "ledger_row": rows[i], "native_gate": {"native_input": {"path": "native"}}}
             for i in (0, 5, 6, 7, 8)]
    for case in cases:
        folder = tmp_path / case["design_id"]
        folder.mkdir()
        identifier = case["design_id"]
        if identifier == "8":
            (folder / "execution.json").write_text("{invalid")
        elif identifier != "6":
            (folder / "execution.json").write_text(json.dumps({"status": "failed" if identifier == "7" else "completed"}))
    blobs = {"ledger": {"cases": rows, "generation_plan": {"path": "plan"},
                        "fragment_manifest": {"path": "fragment"}, "settings": {"path": "settings"}},
             "native": {"components": [{"chain_id": "A", "seq": "A"}, {"chain_id": "B", "seq": "A"}]},
             "settings": {}}
    original_load = runner.load
    monkeypatch.setattr(runner, "load", lambda path: blobs[str(path)] if str(path) in blobs else original_load(path))
    monkeypatch.setattr(runner, "plan", lambda *_: {"ledger": {"path": "ledger"}, "fixed_subset_count": 45, "cases": cases})
    monkeypatch.setattr(runner, "verify_ref", lambda ref: Path(ref["path"]))
    monkeypatch.setattr(runner, "case_identity", lambda case: (tmp_path / case["design_id"], {}))
    monkeypatch.setattr(runner, "audit_supplementary_input", lambda *_: None)
    monkeypatch.setattr(runner, "case_reference", lambda row, _: (
        {"reference": "atoms"}, {"scope": "observed" if row["source_kind"] == "observed_fragments" else "generated"}))
    monkeypatch.setattr(runner, "verify_prediction", lambda *args: (args[-2] / "execution.json", "execution-digest"))
    monkeypatch.setattr(runner, "read_atoms", lambda _: ({}, []))
    monkeypatch.setattr(runner, "remap_chains", lambda atoms: atoms)
    monkeypatch.setattr(runner, "geometry_report", lambda *_: {
        "chains": {key: {"exact_expected_sequence": exact, "contiguous_from_one": True} for key in ("A", "B")}})
    monkeypatch.setattr(runner, "compare_complex", lambda *_: {"primary_accuracy_eligible": True})
    cfg = {"prediction_plan": {"path": "plan", "sha256": "hash"}, "prediction_array_job_id": 1}
    report = runner.run(cfg, tmp_path / "assessment")
    assert report["fixed_denominator"] == len(report["cases"]) == 45
    assert report["counts"] == {"assessed": 2, "outside_current_prediction_batch": 40,
                                "prediction_missing": 1, "prediction_failed_or_incomplete": 1,
                                "integrity_or_assessment_failure": 1}
    assert report["cases"][0]["comparison"]["primary_accuracy_eligible"] is exact
    generated = report["cases"][5]["comparison"]
    assert generated["full_anchor_comparison_eligible"] is exact
    assert generated["primary_accuracy_eligible"] is False
