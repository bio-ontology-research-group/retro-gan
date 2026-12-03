# Supplementary generation reconciliation, 3 December 2026

At 14:49 UTC, IBEX accepted eight additional RF3 predictions as array 57033202 and CPU preparation of three additional inputs as job 57033203. The first eight passed native preparation in job 57032558. The ten original predictions in array 57027950 and their assessment retain their existing job IDs and dependency. Of the 45 frozen rows, 18 have prediction jobs, three await CPU preparation, five have failed generation sources, and 19 await generation. [Eight-input audit](supplementary-rf3-increment8-parent-review.json), [ORIX pool result](experimental-rfd4-generation-pool-436367-result.json).

The new eight-case array and the five existing RF3 arrays can run on 13 measured 80 GB A100 nodes. The scheduler accepted the placement changes in place for the five pending arrays. Their task lists, limits and assessment dependencies matched before and after. The new array also retains the minimum GPU-memory check at startup. Scheduler records are in `work/ibex-reconcile-current/rf3-node-expansion-before-after.txt` and `work/ibex-reconcile-current/rf3-increment-launch-receipts.txt`.

## Earlier snapshot before the first pristine RFD4 completion

Ten of 70 planned native draws have verified outputs. These are the ten dense RFD3 joint draws. They support 20 of 80 paired rows, comprising ten original pairs and ten partner swaps. The swaps reuse sequences and add no native draws. No monomer draw has a verified output in this snapshot.

At that snapshot, the two planned pristine RFD4 draws in ORIX job 436229 were pending. On both earlier launches, only seed 17 reached the worker, and neither launch reached full simulation. Seed 23 remained unstarted. The version 1 and 2 failure receipts are preserved separately. The ledger reserves one scientific row per seed and records version 3's distinct output path without treating any startup failure as a completed draw.

Of the 45 fixed refolding rows, ten have generated or derived sequence pairs currently available, five are observed controls in the frozen manifest, and 30 still lack a generated pair. No refolding jobs were submitted. On completion of job 436229, verify both receipts, the full-simulation call counts and exact output hashes before changing the two pending rows.

The ledger uses the original generation plan and index implementation. It records all 70 native IDs, 80 paired rows, 40 monomer rows and 45 refolding rows. Retrieved paths are mapped to the original verified structures and execution receipts without editing the originals. The audit ledger is `work/supplementary-generation-reconciliation-v1/ledger.json`, SHA256 `61f2f928fd36b6b3df2197f7e549653f8f5656e6f567e416efc8ef8f67c283ea`. [Version 1 startup review](experimental-rfd4-packed-435004-failure-review.json), [version 2 startup review](experimental-rfd4-packed-435631-result.json), [version 3 submission](experimental-rfd4-packed-v3-submission-436229.json).

## Frozen first-increment snapshot before the ORIX pool

The later checkpoint contains 16 valid native draws, two terminal Eco8 joint failures and 52 pending native draws. The frozen index now has 26 valid paired rows out of 80 and four valid monomer rows out of 40. Both interrupted Eco8 joint draws retain their original failure evidence and contribute no joint reference.

Of the 45 fixed RF3 rows, ten remain registered to array 57027950, eight new inputs are ready for CPU preparation, two remain unavailable because their sources failed, and 25 await source outputs. The eight new cases are five RFD3 swaps, the Ec83 pristine joint and swap, and the Eco8 pristine independent pair. Only the Ec83 joint case has a scaffold reference, reserved for assessment. The 18 sequence pairs in the existing and new input sets are distinct.

The eight inputs and checksummed ledger were staged and verified on IBEX. CPU job 57032558 was submitted once at 14:37:16 UTC with eight CPU cores, 32 GiB and a 20-minute cap. At 14:38:06 UTC it was pending for priority. The proposal is `outputs/joint-rf3-supplementary45-cpu-increment-v1/cpu_increment_proposal.json`, SHA256 `92bfc26441deb4d9ad74ff3cb4175f7182d9bbc8b50b76f5b63c35668d7de316`. The paired index in the same directory has SHA256 `f263b00255cea9a676142a76aad4539f8941e5f7fbc0f3d28a5a5eda7d5797a2`. [Monomer audit](experimental-monomers-436339-parent-review.json), [Eco8 joint failures](experimental-rfd4-packed-reload-436306-result.json).

The additive GPU dispatcher can build a new array plan once all eight native CPU receipts are available. It verifies ordered membership against the 45-row ledger, excludes every case in the prior immutable array plans, checks sequence-only native preparation and uses the original predictor. The live ten-case snapshot is unchanged. A local mapping check used the exact staged eight input IDs and synthetic completion receipts to exercise the mapping without launching prediction. A production plan still requires actual CPU receipts and separate GPU approval.

## Eight-case assessment

At 14:52:48 UTC, IBEX accepted CPU assessment 57033350 with an `afterany` dependency on all eight tasks in array 57033202. The assessment retains all 45 rows and checks the geometry of each available prediction. One row also compares with its generated scaffold. The other 37 rows remain outside this batch. The existing ten-case assessment 57029894 was still waiting for its own array. The three-input preparation job 57033203 was pending.

The repository copy of the eight-case GPU launcher, `scripts/hpc/ibex_rf3_fixed_panel_unpinned_predict.sbatch`, matches its frozen copy byte for byte (SHA256 `52324e806b078d9f2131905c8da5b0bad07446adc918468b61ae19db450e9d4b`). The CPU launcher, `scripts/hpc/ibex_rf3_supplementary_increment_assess.sbatch`, matches its frozen copy byte for byte (SHA256 `359f8f35224abb84958b31f6cbca4fbe6b59472003b05949ecbaa3e48d9db128`). The scheduler receipt is `work/ibex-reconcile-current/rf3-increment-assessment-launch.txt`.
