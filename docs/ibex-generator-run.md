# IBEX generator execution

The first real selected-protein generation completed on IBEX, preserving all
3,392 samples for 212 held-out RT/family cases. The checkpoint was selected by
validation likelihood before test generation. Sequence validity does not establish
RT binding or functional retron activity. The tracked execution receipt is
`configs/hpc/ibex-generator-20261202.json`.

## Isolated environment

The existing `esmfold_hf` environment supplies Python 3.10.20 and Torch
2.5.1+cu121; its contents were not changed. Project-local dependencies pin
Transformers 4.49.0, PEFT 0.14.0, Tokenizers 0.21.4, Safetensors 0.7.0 and
Accelerate 1.12.0. Downloads and staging occurred outside GPU allocations.
CPU compatibility job 56925947 completed successfully, including an actual
forward/backward update and adapter save/reload equality check.

## First generation

Job 56927527 completed with exit 0:0 in 60 seconds; generation itself took
50.806 seconds on one NVIDIA A100-SXM4-80GB. It requested eight CPUs, 8 GiB host
memory and 15 minutes. Maximum host resident memory was 3,595,920 KiB.
The GPU allocator recorded 12.815 GB peak allocated tensors and 84.530 GB peak
reserved memory. These are different measurements: they do not prove an
intrinsic 80 GB requirement. Subsequent jobs conservatively reuse the verified
80 GB configuration with the same batch of 64 targets and 16 samples per target.

All 3,392 generated strings independently match decoding of their raw token IDs
with the SHA-pinned RNAtranslator tokenizer. All terminate with EOS and contain
only A/C/G/U; none contains an unknown token or unexpected padding. The internal
generation report contains 3,392 distinct strings and zero exact training RNA
matches. Local alignment and pooled covariance-model assessment are separate
comparisons; exact nonidentity alone is not evidence of novelty.

Artifacts are retained locally under
`outputs/generator-evaluation-full5518-v1/generation/protein-seed17` and
`data/results/ibex_generator_primary_56927527`.

## Scheduling and followups

IBEX forbids direct user requests for `gpu` or `gpu4`: its site submission
plugin automatically maps a normal `batch` GPU request to eligible partitions.
The initial test-only forecast was four days away, but the real job backfilled
after 76 seconds. A requested hold raced with this start: the scheduler marked
the already-running job with zero priority, but it continued to successful
completion. No duplicate ORIX generation was submitted, and no cancellation was
performed.

The inventory advertises no A100 device-memory feature. Followup jobs use a
normal node constraint to `gpu109-09-l`, whose 80 GB GPUs were measured in the
successful job, and retain a runtime memory guard. They use no special reservation.
Job 56928075 generated the remaining pretrained, null, family and shuffled-RT
conditions, preserving the completed protein run; it completed with exit 0:0
in 5 minutes 12 seconds. Job 56928076 scored the four primary likelihood/ranking
conditions and completed with exit 0:0 in 1 minute 15 seconds. Each used a
separate finite 15-minute allocation. Their full outputs are local under
`outputs/generator-evaluation-full5518-v1`; execution and resource receipts
belong in the tracked JSON above.

The pooled independent CPU assessment uses all 16,960 samples, 212 native
references and 17,171 composition-preserving shuffled controls. One empty
generated string remains in the denominator but cannot be searched. All raw
token/string and validity-flag checks agree with the generation records. There
are 19 incomplete or otherwise invalid samples, retained without selection.
The pooled search uses Z=10.220684 Mb, reflecting both strands, and the same
21 pinned covariance models and 961 distinct training RNAs across all five
conditions. It completed successfully in approximately 377 seconds for searches
and parsing. No generated sample passes the strict structural diagnostic, versus
211 of 212 native references. Full results are retained under
`outputs/generator-assessment-full5518-v1`, with a compact tracked report at
`reports/generated-rna-independent-assessment-20261202.json`.

The alternative ORIX scripts were prepared for review but have not been submitted.

## Numerical sensitivity check

CPU-only job 56930848 reused the same selected protein adapter, frozen data,
Torch 2.5.1 environment and batch size, scoring 212 native and 208 within-family
swapped examples in FP32 without ranking. It completed with exit 0:0 in 26 seconds,
using at most 5,773,460 KiB host memory. GPU BF16 remains the primary result; the
audit changes both hardware backend and arithmetic precision, not the model.

The mean shuffled-minus-native effect is 0.003086786 nats/nt under GPU BF16 and
0.003140287 under CPU FP32. The corresponding group-bootstrap 95% intervals are
[0.001622779, 0.004557967] and [0.001725024, 0.004666766], across 208 pairs and
115 independent groups. The average effect survives this numerical check;
7 of 208 individual pair effects change sign. The mean absolute change in
individual effects is 0.0006013 nats/nt, so very small per-pair effects require care.

Raw audit files are preserved as byte-identical regular files under
`outputs/generator-fp32-56930848`. The reproducible comparison is under
`outputs/generator-precision-audit-full5518-v1`, with its compact tracked report
at `reports/generator-precision-audit-20261202.json`.

## Fixed replication scoring

After all six replication training runs finished, their adapter files and training
reports passed 38 local-to-IBEX checksum comparisons. Job 56932547 then scored
the protein, null and family models trained with seeds 23 and 41, using the same
Torch 2.5.1 GPU BF16 inference environment as the primary comparisons. This was
likelihood-only evaluation: no additional generation, ranking or model selection.
It completed with exit 0:0 in 20 seconds, with maximum host memory 1,195,888 KiB.
Every model has 212 native likelihood records; each protein-conditioned model
also has 208 within-family swapped records. The CPU training backend of the null
replications remains explicit in their execution receipts. All six outputs are
under `outputs/generator-evaluation-full5518-v1/likelihood`, alongside the primary
runs, with separate seed names and immutable primary results.
