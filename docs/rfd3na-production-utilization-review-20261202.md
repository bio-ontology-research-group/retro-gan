# RFD3NA production utilization: evidence and next validation

No code change or new job was made for this review. It uses the preserved default-mode H200 capacity run433033, the pinned native source, live scheduler inventories, and official hardware documentation. Repeated low-use short jobs are not proposed as a workaround.

## What actually used the GPU

`outputs/joint-rfd3na-full-433033/gpu-utilization.csv` samples the allocated device every2seconds. The allocation lasted111seconds; native subprocess91.63seconds. Approximate phase boundaries, based on telemetry and native warning timestamps rather than a profiler:

-20:08:17.879–20:08:51.962: about34seconds of imports, checkpoint/model setup and input processing;0–3% utilization. Native log records initial input parsing20:08:44 and pipeline parsing20:08:52.
-20:08:53.966: dense initialization ramp,62% utilization and about101,001MiB device memory.
-20:08:55.975–20:09:42.119:24 consecutive samples at76–93%, mean81.875%; approximately48seconds of sustained GPU work including sampling.
-20:09:44.123–20:09:58.156: about14–16seconds dominated by output conversion/writing and teardown. Native CIF warning occurs20:09:54. Device memory stays reserved until process exit.

Whole-interval mean40.10% is not the sampling-kernel utilization. The sustained section clears75%, but the overall command does not qualify a long ORIX run. Removing startup alone may still leave an approximately12-second CPU output tail per48-second GPU draw; that would also need overlap or removal from the GPU allocation.

## Native reuse and reproducibility constraints

At Foundry1acc43ad:

-`_core/inference_engines/base.py:129` caches initialization via `initialized_`; an engine can serve multiple inputs without reloading weights.
-`engine.py:238` loops over native input batches sequentially, including `_model_forward` and output dump before proceeding.
-`trainer/rfd3na.py:224–236` runs the network, then builds atom arrays in the same validation call. Output conversion is not presently dispatched to an independent CPU worker.
-`base.py:97–100` seeds before input canonicalization, pipeline and model construction. `fabric.py:289–302` constructs initially randomized model parameters before loading trained weights. Thus simply calling `seed_everything(seed)` on a cached engine skips RNG-consuming initialization and does not establish equivalence to an isolated draw. Multiple inputs under one engine seed also do not implement the predeclared independent per-case seeds.

A persistent-engine route would need an explicit equivalence audit of Python, NumPy, CPU-Torch and CUDA RNG states at native pipeline/forward boundaries, as well as actual input tensors, checkpoint parameters, output sequences and coordinates. Native preprocessing and CPU decoding would need to overlap GPU sampling without mutating shared state. This is a nontrivial execution change, not a ready drop-in optimization. Do not modify sampling batches/seeds to obtain utilization.

## Least-invasive candidate worth measuring, not yet proven

Separate native processes preserve independent per-draw RNG and the exact default native model path. A bounded pipeline could overlap one large joint draw with a genuinely planned small monomer draw, starting the latter during another draw's CPU phase. No synthetic load, duplicate sample or extra candidate is needed. Each process must retain its own unchanged command, output reservation, seed, source and runtime receipt.

Memory feasibility is not yet established. The full job reserved98.01GiB of a139.81GiB device, leaving only about41.8GiB before driver/other-process overhead; two full joint jobs cannot safely overlap. No actual full-length RFD3 monomer GPU peak has been measured. A small RNA-only planned draw must first have measured memory and phase timings before a packed GPU test can be justified. A pessimistic bound, additional margin and bounded concurrency are required; predictions from sequence length alone are not proof.

Only8RNA-only draws exist for this backend, so pairing every one of31remaining joint draws with RNA is not possible. Smaller protein-only draws may help after measurement, but the585-aa monomer is not assumed to fit beside a full joint draw. Consequently, current evidence does not establish a complete ORIX production schedule that reaches75% for every requested GPU. A measured packed test and a full manifest-based occupancy plan would be needed before a long run. If they cannot reach the threshold, keep this backend blocked rather than disguise low use with short jobs.

## Other authorized capacity

Live IBEX `sinfo` advertises A100,V100,P100,P6000,GTX1080Ti andRTX2080Ti; noH200 or larger-memory GPU type. The [official IBEX hardware table](https://docs.hpc.kaust.edu.sa/systems/ibex/compute_node.html) specifies80GB for its A100 nodes. This cannot accommodate the measured95.53GiB allocated peak.

The current Shaheen connection exposes CPU partitions and untyped graphics GPUs inPPN. That inventory supplies no verified>=110GBGPU. Its [official introduction](https://www.hpc.kaust.edu.sa/sites/default/files/2025-10/2025-10-28-1-2-ShaheenIII_Introduction.pdf) describes the Grace-Hopper expansion as96GBHBM perGPU, also below the measured default-mode peak; public documentation is not proof of this account's access to a separate GPU system. No new GPU allocation was requested to inspect hardware.

ORIXH200 is therefore the only currently verified adequate device among the authorized inspected resources. The default-mode H200 result remains valid evidence; this compute-planning limitation does not justify switching to the non-equivalent upstream low-memory branch silently.

## Atom-count correction and exact-zero embedding candidate

The completed585-aa/129-nt case has the most residues, but is not the largest native atom-pair problem. Audit `reports/joint-codesign/matched-46-atom-memory-audit-20261202.json` covers all46 completed native input gates (40new,6reused). RFD3 preparation contains5placeholder atoms/protein residue and12/RNA residue. The pinned inference pipeline subsequently pads canonical protein tokens to14atoms and RNA tokens to23 (`transforms/virtual_atoms.py:229–236`, `pipelines.py:475`; actual resolved runtime uses `association_scheme=atom23,n_atoms_per_token=14`). Thus585/129 gives11,157model atoms, whereas467/225 gives11,713 and496/197 gives11,475. The largest case has10.22% more dense atom pairs than the successful H200 pilot. These expanded counts are source-derived, not runtime tensor measurements; neither H200 capacity nor any optimized80GB route is proved for the whole panel.

The14.84GiB failed A100 allocation is consistent with a BF16 copy of the11,157×11,157×64 sinusoidal embedding (14.839GiB). This is shape-based attribution, not an allocator tensor trace. `SinusoidalDistEmbed.forward` (`model/layers/blocks.py:202–233`) computes dense differences, norms,32frequencies, sine/cosine tensors, concatenates64channels, applies a bias-free linear layer, and only then multiplies the false conditioning mask. All-free inputs have no fixed-coordinate, fixed-sequence, or unindexed motif flags: native `conditioning_base.py:54–60` combines those flags; `design_transforms.py:222–223` multiplies motif coordinates by their union. Reference coordinates start atzero and only fixed-sequence positions can be populated (`design_transforms.py:176–177,226–279`). The existing preflight rejects any nonzero motif annotation; actual post-transform tensors still require direct inspection in a numerical harness.

A strictly guarded inference-only exact-zero path is the smallest promising change: when positions are finite exactzeros, the boolean pair mask is entirelyfalse, gradients are disabled, and bias-free projection weights are finite with safe bounds for the active dtype, the sinusoidal output is zero. It could return that same dense zero tensor while skipping the much larger temporary arrays. Autocast output dtype must come from the actual linear projection semantics, not from the position dtype. A finite-weight check alone is insufficient because casting or accumulation can overflow. Unsupported inputs, training, nonzero masks, unsafe weights, and dtype/layout mismatches must retain the unchanged native forward. The independent model agent is preparing a standalone candidate and equivalence harness; no production source has been changed by this review.

Crucially, this shortcut does not bypass `pair_mlp`, `process_pll`, `pairwise_mean_pool`, `project_pll`, or the dense attention path (`encoders.py:273–305`). It must preserve the learned atom-to-token correction omitted by upstream `low_memory_mode=True`. The analogous reference-position embedding could be investigated separately; it is not needed in the first narrow patch.

Required validation before production integration: exact masked embedding comparison using the actual checkpoint in CPUFP32 and GPUBF16/autocast; actual native input tensors from all-free synthetic and mixed-length cases; negative controls for any nonzero conditioning, training/gradients, invalid values, unsafe projection ranges and unsupported dtypes; full dense initializer outputs including corrected token-pair state; RNG-state equality; then same-seed native denoising sequence/coordinate comparison on a small completed-budget case. Finally measure actual allocated/reserved memory and runtime on467/225 (largest atom count), retaining original failures and declaring the execution revision prospectively. A result need not be bitwise equal merely because the algebra is equal; any numerical discrepancy must be quantified and reviewed before claiming equivalence.

If the exact-zero guard cannot cover an input, row-blocking the sinusoidal construction and linear projection is another possible route: each row depends only on its own pair distances, while the final full dense output and all downstream reductions remain unchanged. Different GEMM dimensions can alter floating-point rounding, so that route requires its own explicit numerical equivalence test and is not presently implemented or approved.

## Actual GPU guard failure and narrow BF16 revision

The original guarded shortcut passed the CPU actual-checkpoint initializer comparison in FP32 and CPU BF16 autocast. That proof covered the tested CPU feature dtype; it did not establish activation under native GPU input conversion. In GPU software experiment56961354, Fabric supplied BF16 position tensors of shape2040×3. Both fresh native200-step development samples completed, but the proposed optimized worker recorded zero shortcut calls and one native fallback (`unsupported_input_dtype`), then correctly failed its activation requirement. Its comparison remains failed, with raw outputs and receipts preserved; it is not evidence that the optimized GPU path is equivalent.

The reviewed narrow revision changes only the position-dtype guard from FP32 to FP32-or-BF16. Exact-zero finite positions, all-false boolean masks, inference/no-grad mode, bounded finite FP32 projection weights, and the native dtype probe remain mandatory. New native-class tests cover both position dtypes with and without autocast and retain the BF16 nonzero/nonfinite fallback cases. The second GPU software proof uses a separate immutable snapshot and output root, with unchanged native model,80-aa/40-nt input, seed17 and200steps. Its result is pending; successful GPU equivalence is still required before the separate largest-atom-count capacity experiment, whose production authorization and old helper pins remain unchanged. Neither the failed GPU proof nor the CPU proof establishes80GB full-size capacity.
