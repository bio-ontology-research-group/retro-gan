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
matches. Local alignment and pooled covariance-model assessment are separate,
pending comparisons; exact nonidentity alone is not evidence of novelty.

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
Job 56928075 generates the remaining pretrained, null, family and shuffled-RT
conditions, preserving the completed protein run. Job 56928076 scores the four
primary likelihood/ranking conditions. Each is a separate finite 15-minute
allocation; current states and final receipts belong in the tracked JSON above.

The alternative ORIX scripts were prepared for review but have not been submitted.
