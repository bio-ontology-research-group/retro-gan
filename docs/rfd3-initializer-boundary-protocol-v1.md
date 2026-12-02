# Prospective RFD3 initializer-boundary proof

This diagnostic tests the exact computation changed by the guarded zero-mask shortcut. It does not replace, reinterpret or edit the historical whole-sampler GPU proofs: each keeps its original acceptance rule and outcome. The native sampler's observed non-repeatability and its documented CUDA indexed-mean operation motivate this separate, prospective test; they do not excuse initializer differences.

## Fixed experiment and acceptance

Use the same pinned native Foundry source, pristine RFD3NA checkpoint, native BF16 mixed precision, seed 17 and all-free 80-protein/40-RNA development input as the earlier GPU proof. Native configuration still declares 200 steps, but the diagnostic deliberately exits at the initializer boundary before any step executes. No denoiser setting or implementation changes.

The native engine supplies the actual feature dictionary after its standard preparation and precision conversion. A temporary initializer instance wrapper evaluates three branches in this order: original A, original B, and the guarded shortcut. Each branch restores an independent copy of the same Python, NumPy, Torch CPU and all-device CUDA RNG states. All branches use the actual EMA inference weights and original full initializer; only the third temporarily replaces its motif-distance embedding.

Acceptance requires all of the following, with no tolerance:

- Every initializer output tensor has the same bytes, dtype, shape, stride, storage offset, layout, device and gradient flag across all three branches.
- Every input feature, including metadata, is identical before each branch and unchanged afterwards. Every exposed motif-condition feature is false, and actual motif-position inputs are BF16.
- Model-state hashes are identical before/after every branch and across branches; all RNG records are identical and unchanged.
- Both learned correction modules, `process_pll` and `project_pll`, execute once per branch. The third branch executes the shortcut once with zero fallbacks; original controls install no shortcut.
- Motif and initializer overrides are restored, and no denoiser call or generated sample occurs.

The original/original repeat is mandatory: a repeatability failure at this boundary fails the test rather than creating a tolerance. A private stop exception exits the native engine before the sampler, outside ordinary per-design exception handlers. Full per-branch tensor hashes and state records, resolved native configuration, source/checkpoint/helper identities, failure records and resource measurements are retained in a fresh output directory. Failures are not retried automatically.

## Proposed resources and command

Preparation is file staging and checksum verification on CPU, without loading another checkpoint. Reuse the verified IBEX `rfd3na-cached-v2` environment. Proposed single allocation: one generic A100 with at least 35 billion bytes of device memory, 8 CPUs, 32 GiB host memory, 10-minute cap. The prior unchanged 80/40 complete sampler already ran on this GPU class; this proposal makes no largest-case capacity claim. There is no new CPU checkpoint-load job or ORIX utilization qualification request.

The launcher `scripts/hpc/ibex_rfd3_initializer_boundary.sbatch` accepts the reviewed immutable snapshot-manifest SHA256 as its only positional argument. Its new snapshot root is `outputs/source-audit/rfd3-initializer-boundary-v1`; its new output root is `outputs/software-validation/rfd3-initializer-boundary-v1-JOB/validation`. Preserve the reviewed project modules, helper, existing CPU/GPU proof utilities imported for unchanged hashing/input validation, native development fixture and new protocol under that snapshot. Validate every snapshot file before execution; upstream checkout and checkpoint remain shared read-only verified inputs. The launcher records allocated-device UUID utilization, driver/device details, process resource usage and its own hash.

Exact Python interface:

```text
smoke_rfd3_initializer_boundary.py
  --source outputs/tools/foundry-1acc43ad
  --checkpoint checkpoints/joint-codesign/rfd3na/rfd3na-1190.ckpt
  --checkpoint-receipt checkpoints/joint-codesign/rfd3na/manifest.json
  --prepared SNAPSHOT/configs/joint_codesign/synthetic_40rna_80protein_v2
  --protocol SNAPSHOT/configs/joint_codesign/rfd3_initializer_boundary_v1.json
  --output FRESH_OUTPUT --threads 8
```

No snapshot staging, job submission or acceptance-policy activation is authorized by this document alone.

## Prospective capacity acceptance amendment

If independently reviewed and successful, this exact boundary proof may become a prerequisite for a **separately authorized** largest-case capacity trial. Such a trial would bind the successful receipt, helper/source/checkpoint/Torch identities and unchanged dense downstream computation, disclose the separate optimized implementation, and preserve the original A100 memory failure and H200 result. Native whole-sampler bit reproducibility would not be claimed. A successful small-input boundary proof cannot establish that every larger input fits, that it produces valid geometry, or that sequences are retron RTs/RNAs.

The existing capacity wrapper's old proof pins remain unchanged and blocked. Any capacity repinning, production-policy change, scientific-draw registration or additional submission requires separate parent review. This prospective amendment does not convert either historical GPU proof into a pass and does not authorize capacity execution.
