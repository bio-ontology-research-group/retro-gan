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

## Active modeling goal, extended 2 December 2026

The user explicitly requested continued work through trained models and evaluation, with reviewed pushes authorized throughout this session. This extends the bounded launch into an evaluated modeling study. An unfavorable result against a baseline is a scientific outcome, not a reason to omit the requested model experiment. It still prevents claims of demonstrated specificity or useful selective generation.

The next dataset is the complete identified SPIRE locus harvest, filtered using prespecified RNA significance, covariance-model coverage, predicted-CDS quality and association-ambiguity criteria. The primary generated object is a **CM-supported RNA region**, not a verified complete retron precursor. Keep a separate released natural-RNA source for external evaluation; native RNAs and engineered donor-containing RNAs must not be conflated.

Before evaluating new models, freeze the input hashes and connected-component partitions. The main exclusion graph connects RT alignments at 70% identity and 80% coverage of both sequences, RNA alignments at 80% identity and 80% coverage of both sequences, exact sequences, overlapping genomic RNA regions and source genomes. Additionally connect near-identical RNA containment matches (90% identity, 90% coverage of the shorter sequence, at least 60 aligned nucleotides), to prevent a CM fragment and its full precursor crossing partitions. Report available components and per-family support before selecting a feasible partition. Any weaker sensitivity split remains separately named. Do not promise absent remote homology or unseen foundation-model pretraining sequences.

Recognition experiments compare composition, nearest-RT transfer, available catalog-family information and frozen protein/RNA embeddings against a trained paired scorer. An actual pretrained protein-to-RNA model should also be evaluated by teacher-forced RNA likelihood, with per-nucleotide normalized likelihood declared primary and unnormalized likelihood reported as a length-sensitive secondary score. All assays remain native-association retrieval unless separately backed by measurements. Report full-candidate and within-RNA-family retrieval, candidate counts, chance-relative performance and confidence intervals resampling independent components.

Generation experiments compare the pretrained protein-to-RNA model with retron adaptation, an equally trained constant-protein control, and family/nearest-neighbor sequence controls where the required annotations exist. Protein-shuffle checks must establish whether conditioning affects held-out likelihood; training with shuffled within-family associations is an additional diagnostic when family support permits it. Choose training duration and hyperparameters from validation data only, then freeze them before test evaluation. Preserve model weights, software/checkpoint identities and inference commands.

Generated sequences are evaluated for valid alphabet and termination, length, novelty against training RNA, diversity, and independent covariance-model support. A score from the same learned association model is diagnostic only; it cannot validate binding or function. Do not optimize designs against the held-out test sequences. Report failures and negative comparisons alongside any improvements.

Completion requires saved trained recognition and conditional-generation artifacts, reproducible held-out evaluations against the controls, reviewed source/data manifests, and a candid assessment of whether the results support more than family recognition. Experimental specificity and functional validation remain unperformed unless genuine measured data are recovered. The seven-system published exchange panel is desirable external evidence, but numerical outcomes or constructs must not be invented from an inaccessible raw-data table.
