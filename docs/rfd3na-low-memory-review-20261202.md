# RFD3NA memory-mode review after the full-size A100 failure

Read-only review of pristine Foundry commit `1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb`. No model, input, source, or job was changed. The failed original attempt remains in `outputs/joint-rfd3na-full-56954614` and `reports/joint-codesign/rfd3na-full-failure-56954614.json`.

The released `low_memory_mode=True` option directly addresses the failing dense atom-pair allocation, but it is **not established as mathematically equivalent chunking**. Treat it as an explicitly declared upstream inference mode before benchmark freeze, not a silent resource-only change.

## Exact upstream behavior

All paths below are under `outputs/tools/foundry-1acc43ad/models/rfd3na/`.

- `docs/input.md:70` and `configs/inference_engine/rfdiffusion3.yaml:66` document memory-efficient tokenization, default false.
- `src/rfd3na/engine.py:200–203` sets `RFD3_LOW_MEMORY_MODE=1` when the option is true, before model initialization. It does not clear an already inherited value when false. Launchers must clear that environment variable and rely on the recorded explicit config.
- `src/rfd3na/model/RFD3.py:42–51` reads this variable and passes `use_chunked_pll` into `TokenInitializer`.
- `src/rfd3na/model/layers/encoders.py:135–152` constructs sparse pair embedders referencing the **same trained** motif/reference embeddings, single/token projections and pair MLP. `chunked_pairwise.py:142–150` deliberately avoids registering duplicate checkpoint parameters.
- `encoders.py:237–247` caches static projections and returns without allocating the full atom-pair tensor. `chunked_pairwise.py:230+` computes pair features only for attention-indexed neighbors, with shape approximately `[batch, atoms, neighbors, channels]` instead of `[atoms, atoms, channels]`. The released checkpoint uses atom-pair width16 and local attention neighborhoods128. This should avoid the exact dense sinusoidal embedding that failed, but peak memory and runtime remain unmeasured.
- **Non-equivalence concern:** the early return also bypasses the dense branch's `process_pll → pairwise_mean_pool → project_pll` correction to token-pair features (`encoders.py:285–292`). Those operations are not reproduced by the sparse helper. It additionally bypasses the initializer atom transformer; that particular skip is inert for this checkpoint because its configured block count is zero. The missing learned pooled correction is still a real computation-path difference; no evidence establishes that its weights or output are zero.
- `RFD3_diffusion_module.py:340` also switches token attention from dense masked evaluation to gathered sparse evaluation. `attention.py:395–405` versus `407+` uses the same selected neighbor indices, but ordering/kernels can change floating-point behavior.

The released checkpoint, 585 protein residues, 129 RNA residues, all-free conditions, seed17, 200 diffusion steps, one sample and atom-geometry sequence readout can all remain unchanged. The native inference algorithm path cannot be called identical.

## Minimal reviewable implementation, if parent selects this mode

Add an explicit project CLI/config flag to `joint_diffusion.run`, append native Hydra override `low_memory_mode=True`, and record this mode in execution plus the already captured resolved config. Clear any inherited `RFD3_LOW_MEMORY_MODE` in the child environment before native engine construction, letting the explicit config set it. Observe `token_initializer.use_chunked_pll=True` in the runtime audit after native initialization. Preserve the original failed allocation and use a fresh output root with an explicit remediation link; no sample-quality selection.

A benchmark using this mode must declare it consistently for all RFD3NA cases and monomers and freeze a new runtime policy. The existing dispatcher already compares all normalized runtime fields, so mixing false/true silently should fail. Do not shrink the biological-length problem, change checkpoint/steps, or patch upstream pooling to create an unreviewed third implementation.

## H200 alternative: current read-only evidence

At about20:03 UTC on2026-12-02, the PI H200 node had all8 GPUs allocated (`AllocTRES gres/gpu=8`) despite28 CPUs free. PI account usage had dropped to3 running GPUs, but physical availability remained blocked. Exact normal 1H200/8CPU/64GiB/30min test-only forecasts were:

- PI allocation:2026-12-03 20:03 UTC.
- Freecycle:2026-12-03 18:42 UTC; this is preemptible.

Forecasts are not availability guarantees (the previous H100 test-only forecast overlooked active group limits). No H200 job was submitted or released. The prior full RFD3 ORIX job remains held.

The dense A100 failure reported77.65GiB process memory plus a failed14.84GiB allocation, already requiring about92.49GiB at that point. A141GB H200 may fit that particular allocation but later dense intermediates could still exceed capacity; completion is not guaranteed. It would preserve the original inference mode and is the scientifically cleaner capacity-only test when an actual slot is available. A short H200 test would still need measured utilization before any long ORIX run.
