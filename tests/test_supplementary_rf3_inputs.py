"""Guard the sequence-only handoff to the shared RF3 evaluator."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_supplementary_rf3_inputs as prep
from run_rf3_evaluator import sequence_input


def test_structure_remapping_agrees_with_frozen_payload(tmp_path):
    path = tmp_path / "binary.pdb"
    path.write_text(
        "ATOM      1  C   ASP B   1     137.132 137.772 111.086  1.00107.73           C  \n"
        "ATOM      2  P     U A   1     135.846 138.327 110.484  1.00107.73           P  \n"
    )
    row = {"protein_chain": "B", "rna_chain": "A",
           "protein_residue_offset": 0, "rna_residue_offset": 0,
           "rt_length": 1, "rna_length": 1, "rt_sequence": "D", "rna_sequence": "U",
           "rt_sha256": prep.digest("D"), "rna_sha256": prep.digest("U")}
    input_path = tmp_path / "sequences.json"
    prep.write(input_path, prep.structure_payload(path, row))
    assert sequence_input(input_path, "test_case") == {
        "name": "test_case", "components": [
            {"seq": "D", "chain_id": "A"},
            {"seq": "U", "chain_id": "B", "chain_type": "POLYRIBONUCLEOTIDE"},
        ],
    }
    row.update(rna_sequence="G", rna_sha256=prep.digest("G"))
    with pytest.raises(ValueError, match="Coordinate-derived sequence mismatch"):
        prep.structure_payload(path, row)


def test_frozen_ledger_keeps_all_rows_and_only_authorized_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(prep, "generated_pair", lambda row, roots: ({}, {}, None))
    monkeypatch.setattr(prep, "observed_pair", lambda row, case: ({}, {}))
    output = tmp_path / "proposed"
    prep.build(output, [])
    rows = prep.load(output / "refold_ledger.json")["cases"]
    plan = prep.load(prep.PLAN)
    assert [row["design_id"] for row in rows] == [row["design_id"] for row in plan["refolding_rows"]]
    ready = [row for row in rows if row["status"] == "ready_for_native_CPU_preparation"]
    assert {row["design_id"] for row in ready} == {
        row["design_id"] for row in plan["observed_controls"]
    } | {
        row["design_id"] for row in plan["native_calls"]
        if row["generator"] == prep.MODEL and row["mode"] == "joint" and row["seed"] == 17
    }
    assert len(ready) == 10
    assert all(list(row["commands"]) == ["prepare"] for row in ready)
    with pytest.raises(FileExistsError):
        prep.build(output, [])
