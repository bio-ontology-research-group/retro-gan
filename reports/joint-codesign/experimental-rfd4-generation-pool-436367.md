# Supplementary RFD4 bounded pool

ORIX accepted job **436367** at 14:18:07 UTC on 3 December 2026. The first check at 14:18:22 UTC reported pending for resources with no estimated start. The scheduler receipt SHA-256 is `22a65bbe92c2a061022dd59a3e54cb13f48e936ebbd016b790fa36d2300f96ac`. Exactly one job was submitted after the three active configuration files passed remote binding checks for all 52 eligible IDs.

The allocation requests one H200, 16 usable CPUs, 192 GiB host memory and 15 minutes. Six workers use the unchanged native generation CLI. The supervisor stops admissions at 660 seconds, caps its run at 850 seconds and stops new calls after a child failure. The first two adapted joint calls are the original Eco8 seeds 17 and 23. Neither failed pristine Eco8 joint call is included. Completion counts and allocation-wide utilization remain unmeasured.

[Active plan](../../configs/hpc/experimental_rfd4_generation_pool_v2.active.json) SHA-256 `7550b1e6851a2a46e81e5b919ea097125d2eb9379845485a497fd2695890a7d4`. Immutable source snapshot inventory SHA-256 `0c831e4ca5dee8ac607a24012956fbe0193631552ce53b0dc6c7efe50beb7de9`.

## Terminal result

Job **436367** ran for 3 minutes 6 seconds and exited with the utilization guard's status 1. All six first-wave adapted Eco8 draws completed, including both original joint seeds. Independent coordinate-derived sequence checks and all 48 native artifact hashes matched. Each adapted joint used the selected update-200 adapter, entered full-noise simulation once and produced one 368-residue protein with one 65-nucleotide RNA. Six later workers were terminated during the refill, and 40 IDs never started. Two terminated workers had entered full simulation. The other four had no native runtime receipt. All attempted and unstarted cases remain accounted for. [Verified result](experimental-rfd4-generation-pool-436367-result.json).

The GPU averaged 41.01% across 86 available samples and 89.79% across 38 active samples. The full-allocation estimate was 37.99–46.42%, with linear interpolation between readings and unsampled edges allowed to range from 0% to 100%. The guard stopped at a 74.13% rolling mean after the first wave finished and the replacement workers were starting. The highest sampled GPU memory was 22,889 MiB. Slurm and the job cgroup both confirmed a 192 GiB RAM limit. The last in-job cgroup check measured a 34.30 GB high-water mark without any memory-limit events. The cgroup was unavailable after exit, so the final high-water mark could not be checked. This run does not qualify longer ORIX generation.
