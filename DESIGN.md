# Retron paired recognition and design

Design owner: Astra; implementation delegated to data, modeling and cluster agents. Started 2 December 2026.

## Scientific claim and first milestone

Use natural retron RT–ncRNA associations to learn family recognition, then use measured partner exchanges to learn finer compatibility. Generation follows an experimentally supported predictor. The first executable milestone is a reproducible public pair dataset, honest association baselines, and a retron RT screen of the v9.1-linked protein catalog. This milestone does not demonstrate binding specificity.

Natural co-location is inferred association. Unobserved exchanges are unlabeled, not negative. Retron activity, direct binding, editing and defense are separate endpoints. A domain-only RT reference cannot silently stand in for a complete enzyme. Retain protein scope and RNA boundary uncertainty in every artifact.

## Evidence and data contract

Preserve original source releases, exact record IDs, retrieval URLs, sequence hashes and derivation steps. Keep RT-only candidates separate from paired sequences; keep measured fixed-RT RNA activity separate from natural pair data. Reject unsupported bases, conflicting IDs and empty sequences instead of manufacturing values. Exact duplicated pairs retain all provenance but contribute only once to training.

Record RT clade, RNA structural family and complete system type separately. They are not interchangeable labels. Avoid dropping the nonrepresentative loci needed to study fine diversity. Catalog representatives are an economical discovery screen, after which all family members and genomic neighborhoods need recovery.

The published retron reference count is not the paired-data count. An initial source audit found 180 supplied RNA sequences among 1,928 reference rows. This must be re-counted from normalized artifacts, with missing/full-protein status reported. SPIRE's published 540 confidently annotated loci are a recovery target, not an already downloaded training set.

## Evaluation contract

Report association retrieval separately from biochemical compatibility. A natural record identifies at least one plausible partner; it does not prove uniqueness. Retrieval metrics must accept multiple known partners and disclose unmeasured alternatives.

Split identical RTs and RNAs through connected components so neither sequence crosses a strict partition. Where genuine homology clusters are available, connect those too. Exact-identity exclusion alone must never be described as a homology-held-out benchmark. Report split sizes and cluster counts, and refuse a training/evaluation claim when independent groups are insufficient. Keep repeated assay constructs together.

Evaluate distinct questions: new combinations of seen partners, new RTs, new RNAs, both partners new, and new families. Within-family evaluation is separate from a family-recognition benchmark. Fit normalization, embeddings derived from data, calibration and hyperparameters using training/validation only. Frozen public foundation encoders can process held-out sequences, with their training-data overlap acknowledged.

Mandatory controls include sequence similarity, family lookup where labels exist, RNA-only and RT-only information, sequence composition and length, and within-family pairing shuffles when enough records exist. For a measured exchange matrix, use training-only row/column mean controls. Report uncertainty at the sequence-cluster level rather than treating matrix cells as independent biological samples.

For example, a 40 × 40 matrix contains 1,600 measurements but only 40 partners on each side. Its off-diagonal cells are not presumed negative. A random 80/20 cell split measures interpolation among familiar partners. Validation used to choose a model is not the final test.

## Models and staged scope

1. CPU baseline: composition/short-sequence features, nearest-neighbor partner transfer and a small learned association scorer. This establishes data and evaluation integrity.
2. Frozen foundation encoders: pretrained ESM-2 for protein and an explicitly identified RNA encoder, with a small trained pair head. Save checkpoint identity and checksum, software versions, pooling, truncation policy and sequence-to-embedding map. A reference encoder baseline is not a claim of state-of-the-art performance.
3. Adapt a contemporary paired model such as ProRB once sufficient independent pairs and measured data exist. Compare it to the simpler controls on the same frozen partitions.
4. Conditional generation: RNA for a fixed RT and protein for a fixed RNA are different decoder directions. Start within validated retron scaffolds. No generic arbitrary-RNA binder claim follows from retron performance. No unmeasured prediction is treated as a validated generated binder.

OpenCRISPR is a close natural-pair methodological precedent; retDNN is a fixed-RT activity baseline. The detailed literature assessment lives at `/mnt/data2/leechuck/gspa/retron-literature/ASSESSMENT.md`. Private correspondence and downloaded papers must not be committed to this code repository.

## Compute and launch gates

Shaheen III handles catalog protein screening and subsequent locus recovery. Inputs are read-only; outputs live under `/scratch/project/k10018/retro-gan`. Use Slurm for compute, make each stage restartable, and retain command, software version, input hashes, Slurm ID and output summary. Check thresholds against the released SPIRE models. Keep subthreshold hits explicitly separate so conservative filtering does not erase potentially divergent candidates.

ORIX handles useful GPU model work only. Download/preprocess on CPU resources, stage inputs before GPU submission, then run a short actual-work pilot on one GPU. Measure utilization on the allocated device. No job longer than about an hour until every requested GPU sustains at least 75% utilization after startup; reduce allocation or move small work elsewhere when it cannot. Do not manufacture activity to meet the threshold. Never interfere with other projects' allocations.

First launch is deliberately bounded: one reviewed CPU catalog screen and a small real-data baseline/embedding pilot, followed by a validation report. A successful locus-recovery and RNA-annotation pilot may extend to the already identified 5,518 SPIRE candidates with unchanged evidence gates. Do not queue large hyperparameter sweeps, full model pretraining or generative campaigns before these results justify them.

## Acceptance evidence

- Source-pinned normalized records with evidence and sequence scope, and an explicit missing-data report.
- Tests that catch mispairing, duplicate/cluster leakage, unknown-as-negative labels and train/test contamination.
- A real-data CPU run with preserved metrics, configuration and limitations.
- A submitted/running or completed Shaheen screen with verifiable job and input provenance.
- An ORIX pilot only when its inputs and GPU implementation are ready; preserve real utilization and throughput, and state honestly if the task is too small for sustained ORIX use.
- Code reviewed by the design owner before cluster submission; failures and unresolved scientific limits recorded.
