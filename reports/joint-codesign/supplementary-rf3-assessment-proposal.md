# Supplementary RF3 assessment proposal

The CPU assessment for the first ten predictions in array 57027950 was submitted once as IBEX job 57029894 at 13:47:50 UTC on 3 December 2026. Slurm confirmed `afterany:57027950_*(unfulfilled)` at 13:47:56 UTC. The report retains all 45 frozen rows, including 35 outside this prediction batch. Missing, failed and integrity-failed predictions retain their rows.

The evaluator checks each prediction against the original sequence-only input, array attempt, execution receipt and output hashes. The five observed reference masks match their frozen binary PDBs exactly and measure agreement with previously exposed fragments. The five generated scaffolds measure sequence-to-structure self-consistency. The same geometry and comparison functions are used for both groups. A wrong sequence or incomplete anchor mapping makes a result ineligible for the respective full comparison. Reference paths are read only by the assessment, after predictions reach a terminal state.

The job uses four CPU cores, 8 GiB of RAM and at most ten minutes. The launcher verifies the immutable source and requires a separate approved configuration with the exact output root. The candidate configuration cannot run an assessment. IBEX preflight verified all ten references and the fixed 45-row plan. Nine focused tests passed, including wrong-sequence handling and preservation of missing, failed and malformed predictions.

- [Candidate configuration](../../configs/hpc/rf3_supplementary45_assessment_v1.candidate.json) SHA256 `71888dabb33a55d1fc0ec46d200b9412ca23c8f8bc429ed031d5758cc2b2dfe2`.
- [Approved configuration](../../configs/hpc/rf3_supplementary45_assessment_v1.active.json) SHA256 `4bfca197ce2d5c942e8fa81a3fe82612190d1a6d0dd0ed8122cb054a4bedda4c`.
- Staged source manifest SHA256 `591ba315b8c8a2c752e4c2a1ae255022739b378d228505c648a42a01a31be206`.
- [CPU launcher](../../scripts/hpc/ibex_rf3_supplementary_assess.sbatch) SHA256 `b8d2f295970da903f509ec6ecdd56dcfa1d3c5008f7fff68eb2e7e5eb1a16410`.
