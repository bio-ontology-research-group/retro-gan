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
