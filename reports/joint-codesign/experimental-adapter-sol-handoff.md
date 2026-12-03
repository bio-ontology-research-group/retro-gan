# Experimental retron training handoff — 2026-12-03 05:18 UTC

Implementation and job actions stopped at parent's instruction. Do not rerun any `work/*/submit_once.py`.

## Current approved job

- ORIX **434927**, submitted exactly once at **05:18:07 UTC**. Last observed state: **PENDING (None)** immediately after submission. No later state was read.
- One H200,8 CPUs,64 GiB,30 minutes; ordinary `pi-hohndor` partition/account/QoS.
- Approved plan `configs/hpc/experimental_rfd4_orix_h200_retained_pilot_v3.active.json`, SHA `0888bcf138747b2bd77f8ea43dfccd7e80e9b2f837fa9c2cb84b1adb80301105`.
- Snapshot `outputs/source-audit/experimental-rfd4-training-retained-v3/SHA256SUMS`, SHA `d05098a0db0c5be9cd9ddb2c2018af9b05378a2571104acc4ec09099ed27bde6`.
- Submission/staging proof: `reports/joint-codesign/experimental-rfd4-h200-retained-training-submission-434927.json`; raw `work/experimental-retained-launch/{stage,submit}.stdout`.
- Remote root `/mnt/data/u/hohndor/retro-gan`; local `/mnt/data2/leechuck/retro-gan`.
- Remote log `logs/experimental-train25-retain-434927.log`.
- Remote output `outputs/experimental-rfd4-fragments-v1-train-retained-v3/`.
- Pending actual artifacts: `device.json`, `autograd-runtime.json`, `gpu-utilization.csv`, `train/both_polymer_gradient_audit.json`, `train/training.json`, `train/validation_history.json`, `train/experimental_training.json`, `train/checkpoint-0025/{receipt.json,state.pt}`, selected/final adapters.
- Initial checks must distinguish startup from steady training, verify both-polymer gradients, actual optimizer updates, frozen weights/reload validation, and allocated UUID utilization. No automatic further retry or continuation. Parent reviews actual completed25 evidence first.

Read-only first command:
```bash
ssh -o BatchMode=yes -o ConnectTimeout=15 orix 'squeue -h -j 434927 -o "%i %T %M %R"; tail -n 35 /mnt/data/u/hohndor/retro-gan/logs/experimental-train25-retain-434927.log'
```
If terminal, collect full output/log and SHA-verify against remote, plus `sacct -j 434927 --format=JobID,State,ExitCode,Elapsed,MaxRSS,NodeList -P`. Agent `/root/cluster_launch` has done exact verified retrieval for previous two attempts and can be reassigned.

## Scientific and environment invariants

- Frozen scientific adapter SHA32dbc750 / shared engine218e8306, prepared manifest6aaa6145; no scientific source edits.
- Existing underlying dispatcher363ac14e is unchanged. V3 wrapper modifies only fresh output constants and adds runtime entrypoint.
- Runtime `scripts/hpc/run_rfd4_retained_graph.py` SHA373b7251 sets only `torch._functorch.config.donated_buffer=False`, needed for existing required `retain_graph=True` per-polymer audit; keeps compiler/arithmetic/objective/precision unchanged. Actual installed config/runtime source hashes are pinned, receipt records flag before loading frozen module.
- Proven driver helper frozen under `outputs/source-audit/experimental-rfd4-training-driver-v2/scripts/hpc/prepare_triton_cuda_driver.py`, SHAd6f3a05f. Real mapped libcuda, cuInit and native CudaUtils compile passed in previous job; job-local aliases only, no stubs/global changes.
- All five experimental systems were previously exposed; supplementary fragment feasibility only, never unseen-generalization or primary catalog qualification.

## Prior failures — preserved and verified

1.434860 failed before LoRA/optimizer construction because Triton could not discover libcuda.8 artifacts verified. Parent review `reports/joint-codesign/experimental-training-434860-parent-failure-review.json`.
2.434897 driver correction worked; native baseline and zero-LoRA validation matched exactly. Failed at first per-polymer gradient audit because compiled donated buffers forbid retain_graph=True.15 artifacts verified. Parent loaded preserved `outputs/experimental-rfd4-fragments-v1-train-driver-v2/train/checkpoint-0000/state.pt`:update0,empty optimizer.state,empty draws,no gradient audit. Review `reports/joint-codesign/experimental-training-434897-parent-failure-review.json`.

No optimizer step occurred in either previous attempt. V3 is same seed17/LR1e-5/25update pilot, fresh output, parent-approved.

## Prospective continuation — NOT approved/staged/submitted

- `scripts/hpc/run_experimental_rfd4_continuation.py`
- `scripts/hpc/orix_experimental_rfd4_train_h200_continuation.sbatch`
- `configs/hpc/experimental_rfd4_orix_h200_continuation_v1.proposal.json`
- `tests/test_experimental_rfd4_continuation.py`

Calls existing frozen experimental `train --resume` through identical retained-buffer runtime entrypoint, total cap200, restores current optimizer/RNG/sampler/history/patience. Bind actual25 `checkpoint-0025/receipt.json` and state SHA, actual GPU model and successful pilot parent review. Proposal intentionally leaves those null. Current30-minute resource proposal must be assessed using actual pilot timing and >=75% steady GPU utilization. Same physical GPU model name required by engine resume identity. Parent-review schema expected by dispatcher: status=`parent_verified_experimental_25_update_pilot`, actual pilot_training_sha256/resume_receipt_sha256, ORIX_continuation_utilization_passed=true.

Working `scripts/hpc/prepare_triton_cuda_driver.py` now adds optional `--max-updates {25,200}` to label continuation provenance; this does NOT modify the frozen d6f3 helper used by current pilot. Continuation calls helper with200. Parent still needs to review/freeze final continuation bytes and evidence.

Latest local checks: six focused tests passed (continuation2,retained-buffer1,driver-path3), continuation shell syntax passed. Original pilot tests5 and retry test1 passed earlier. Tests use project-local TMPDIR and basetemp: local TMPDIR was unset, never rely on `/tmp`.

## Siblings

- `/root/data_pipeline` implements final native-loss evaluator, knows driver fix and no adapted model yet.
- `/root/cluster_launch` performed failure retrieval and native CPU inventory; no running job ownership currently.
- Parent owns final scientific audit, approvals and repository pushes. No new jobs without concrete parent approval.
