# Boltz alignment-condition comparison and training provenance audit

Read-only implementation review, 2 December 2026. The prospective full49 TRAIN-donor MSA condition is defined by `configs/joint_codesign/boltz_full49_training_msa_condition_v1.json`; this audit does not authorize prediction, adaptation or changes to the frozen assessor. The original no-MSA results remain an independent benchmark condition. The [prospective adaptation amendment](joint-adaptation-msa-amendment.md), committed as `ab5f580` before calibration quality or full-panel MSA predictions, designates the MSA condition globally as the adaptation teacher; reviewed qualified manifests and the provenance adapter remain prerequisites.

## Existing support

`joint_structure.boltz_gate` already records continuous protein and RNA residue-mean pLDDT, both directed protein–RNA ipTM values, sequence/position/backbone validity, residue contacts and severe clashes. Its fixed policy and unchanged assessor can be used for both conditions. These are confidence and geometric diagnostics for predicted labels, not experimental accuracy, binding or retron activity.

`report_boltz_panel_outcomes.py` preserves every original case, reports failed/missing/interrupted predictions and assessments, checks execution identities and main artifact hashes, and counts qualified training and validation structures. However, it deliberately pins the no-MSA input hashes and runner identity and only exports aggregate statuses/qualification. It is not a ready-made cross-condition comparison.

## Minimal separate paired report

Join exactly the same 49 case/pair identifiers, sequence hashes, evaluation groups and original splits: 33 training cases and 16 validation cases. Require identical checkpoint, native Boltz source, sampling settings/seed and filter policy; explicitly allow only the declared protein-MSA input and its audited orchestration differences. Compare native inputs after replacing only the protein `msa` field with the original `empty` value. Never use length alone as sequence equivalence.

Keep all 49 rows and separate training/validation summaries. For each condition retain prediction/assessment status, qualification and failure reasons, protein/RNA pLDDT, both directed ipTM values and their minimum, contacts, clashes and sequence/backbone checks. Report paired deltas only where both results are assessable, explicitly stating that denominator alongside the full planned denominator. Missing scores remain null rather than zero. Include raw/native/effective alignment depth and query-only status without removing shallow cases.

Bind each row to original and derived input, donor/alignment/native-feature, processed artifact, execution, structure, confidence and assessment hashes. **Additional verification needed:** the existing no-MSA summary checks structure/input/policy binding but does not compare the assessment's `confidence_sha256` to the actual execution-bound confidence file. The new report should make that comparison for both conditions without modifying old receipts.

The existing calibration draw uses a different input stem/output layout. Reuse it only through explicit original-case mapping and verified sequence/A3M/native-feature equivalence, retaining its original receipts; do not rename its provenance or take another sample. The 49 cases have distinct evaluation groups, but share RNA families and the same donor pool. Descriptive paired results are sufficient; no independence-based significance claim or new confidence-interval machinery is required.

## Minimal derived-input adapter before adaptation

Current `joint_rfd4_training.prepare` pins the original panel and expects each filter receipt's `expected_input_sha256` to equal the original no-MSA YAML hash. A correct MSA assessment binds a different YAML and therefore **must currently fail** this check. Do not forge an original-input hash or weaken the check globally.

A narrowly reviewed extension should accept an explicit derived-condition manifest and verify its frozen cohort, donor, alignment and native preprocessing provenance transitively back to the original panel and pair/split assignments. Verify the original input hash, the derived input hash and exact JSON equality after removing only the authorized protein MSA change. The filter receipt must bind the actual derived input, actual structure and confidence artifacts and unchanged policy; source case/pair/group/split and both molecular sequences must still match the original records.

Retain duplicate-pair rejection, full sequence/coordinate checks, zero experimental-transfer training cases, frozen model/checkpoint provenance, and the requirement for nonempty qualified training **and** validation sets. Follow the amendment's globally specified MSA teacher-input condition: do not select the higher-confidence condition separately for each case or merge duplicate labels to increase weight. No-MSA versus MSA qualification remains reportable even if either produces zero usable structures.

All mandatory unchanged-generator comparisons and the published RFD3NA→LigandMPNN stage remain required. Changing teacher inputs neither supplies missing experimental evidence nor converts Boltz self-consistency into an independent structural endpoint.

## Implementation review completed

The derived-input training extension and the separate `report_boltz_training_msa_panel.py` now implement these provenance requirements. The original no-MSA reporter and structure assessor remain unchanged. The new report accepts audited poor-quality predictions as observations, while the training path still rejects them; it preserves all 49 outcomes and selects exactly the passing subset from the globally declared condition. Incomplete assessment manifests cannot enter training.

The parent reviewed the implementation and ran 19 focused tests, including an actual invalid-structure assessor subprocess. Checks against the real no-MSA pilot and the first full-panel native receipt verified confidence binding, the native processed files and project-relative cross-host paths without rewriting any receipts. The full calibration reuse check still requires the original completed prediction. See [the native schema audit](../reports/joint-codesign/boltz-msa-reporter-native-schema-audit.json). No full-panel quality result or scientific adapter training is implied by this software validation.
