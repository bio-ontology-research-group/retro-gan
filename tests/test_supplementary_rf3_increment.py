import importlib
import json
from pathlib import Path


def test_increment_excludes_registered_and_keeps_failed_sources(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    increment = importlib.import_module("prepare_supplementary_rf3_increment")
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({"fixed_subset_count": 45, "cases": [{"design_id": "observed"},
                                                                    {"design_id": "queued"}]}))
    monkeypatch.setattr(increment, "ORIGINAL_ARRAY_SHA", increment.ref(prior)["sha256"])
    identifiers = ("observed", "queued", "pending", "failed", "independent")
    plan = {
        "manifest": {}, "native_calls": [{"attempt_id": name} for name in ("failed", "monomer")],
        "paired_rows": [{"design_id": name} for name in identifiers[1:]],
        "observed_controls": [{"design_id": "observed"}],
        "refolding_rows": [{"design_id": name} for name in identifiers],
    }
    monkeypatch.setattr(increment, "checked", lambda path, digest: {"path": str(path), "sha256": digest})
    monkeypatch.setattr(increment, "validate_plan", lambda _: plan)
    monkeypatch.setattr(increment, "terminal_record", lambda *_: ({"attempt_id": "failed", "valid": False}, {}))
    monkeypatch.setattr(increment, "index", lambda *_: {
        "paired_rows": [{"design_id": name, "valid": name == "independent"} for name in identifiers[1:]]})
    monkeypatch.setattr(increment, "sequence_payload", lambda _: ({"sequences": []}, []))
    monkeypatch.setattr(increment, "reference_for", lambda _: None)
    snapshot = tmp_path / "snapshot"
    (snapshot / "scripts").mkdir(parents=True)
    (snapshot / "scripts/prepare_joint_rf3_panel.py").write_text("")
    monkeypatch.setattr(increment, "SNAPSHOT", snapshot)

    output = tmp_path / "out"
    statuses = increment.build(output, [tmp_path / "failed"], [prior])
    assert statuses == {"already_registered_for_prediction": 2, "source_pending": 1,
                        "source_failed": 1, "ready_for_native_CPU_preparation": 1}
    ledger = increment.load(output / "refold_ledger.json")
    assert [row["design_id"] for row in ledger["cases"]] == list(identifiers)
    prepared = [row for row in ledger["cases"] if "commands" in row]
    assert len(prepared) == 1 and prepared[0]["reference"] is None
    assert prepared[0]["commands"]["prepare"][-2:] == ["--phase", "prepare"]
