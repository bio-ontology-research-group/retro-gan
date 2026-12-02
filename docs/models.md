# First association benchmark

This is an initial **native association retrieval** experiment. It does not predict measured binding affinity, establish strain specificity, or validate generated sequences. All training targets are observed natural associations. Swapping partners does not create a negative binding label.

## What runs now

The CPU baseline computes amino-acid mono/dipeptide composition, RNA mono/di/trinucleotide composition, length and ambiguous-character fractions. A ridge map predicts the mean feature vector of the RNAs observed with each RT; a cosine score ranks candidate RNAs. Duplicate provenance entries do not increase a pair's target weight. If one RT has several observed RNAs, all are positives.

Controls are nearest-training-RT transfer, a protein-only tied ranking, an RNA-only training-mean ranking, and a training-set RT-clade-to-RNA-family lookup. Ridge regularization is chosen on validation native-pair retrieval, then evaluated once on test. Family lookup intentionally measures how much can be explained by provided family annotation. Test annotations are used by this control, not by the sequence scorer.

The same small scorer can use frozen ESM-2/RNA-FM embeddings instead of composition. This is an economical pretrained baseline, **not a reproduction of ProRB or a claim of state-of-the-art retron performance**. A more expressive pair model is warranted only after it beats these controls and there are enough independent pairs.

```bash
python -m pip install -e '.[model]'
python scripts/train_baseline.py \
  --pairs data/processed/natural_pairs.jsonl \
  --output outputs/composition-run1 \
  --allow-partial-proteins
```

The partial-protein flag is deliberately required for the initial Census/Mestre dataset, which contains reference RT regions of unverified full length. Every run records protein scope, eligible record counts and the input SHA256. A later full-length dataset must receive a new run directory. Existing output directories are not overwritten.

## Evaluation safeguards and limits

Partner grouping is a transitive connected-component split: rows sharing an exact RT, exact RNA, provided RT/RNA cluster or locus cluster cannot cross train/validation/test. Thus many-to-many observed associations remain together. `--cluster-map` accepts a TSV with `pair_id`, `rt_cluster`, `rna_cluster` and optional `locus_cluster`; `--require-homology-clusters` refuses missing cluster IDs. With no external clusters the result is explicitly **exact-sequence separation only**, not homology-separated generalization. A single giant component and small, nondiscriminatory splits are rejected.

`--holdout-source` puts every component touching that source in test. This is more conservative than splitting source labels while leaving duplicate partners on both sides. There must still be enough independent partners for training and validation.

Test candidates are the distinct RNAs in the test partition. Metrics include mean reciprocal rank, hit@k, recall@k, and RT-clade macro averages when annotated. Hit@k asks whether any observed partner was found; recall@k counts the fraction of all observed partners found. Score ties use exact expectations over random tie order, avoiding inflated results from a favorable arbitrary index. Unobserved candidates remain unmeasured alternatives. The annotated-RNA-family diagnostic restricts candidates using the known native RNA family, reports candidate-count distributions, and is a diagnostic rather than proof of biochemical specificity.

The finalized 180-pair domain-containing feasibility run used 126 training, 27 validation and 27 test pairs. Its composition-pair MRR was 0.337, below the family-lookup control at 0.511. This does **not** pass the decision gate for claiming partner-specific learning. Protein scope is 168 unverified reference RT regions, four accession-marked partial proteins and eight accession proteins marked full length. These numbers belong to the exact input checksum in [`reports/cpu-association-20261202.json`](../reports/cpu-association-20261202.json); they should not be silently attached to a subsequently updated dataset.

## Frozen pretrained encoder pilot

The verified official [ESM repository](https://github.com/Biohub/esm-archive) provides `esm2_t30_150M_UR50D.pt` (592,774,773 bytes). The [RNA-FM repository](https://github.com/ml4bio/RNA-FM) directs checkpoint downloads to [cuhkaih/rnafm](https://huggingface.co/cuhkaih/rnafm), where `RNA-FM_pretrained.pth` is 1,194,424,423 bytes. The tiny ESM contact-regression sidecar is also staged for compatibility with the original loader. The latter RNA-FM LFS SHA256 is `5b5d7d87b37c291ef42c140ef9edf7aea29f255fa2a4fd435f776c52e93d5e99`. The combined download is about 1.79 GB. Checkpoints are staged **before** a GPU job:

```bash
python scripts/fetch_encoder_checkpoints.py --output checkpoints
python scripts/embed_pairs.py \
  --pairs data/processed/natural_pairs.jsonl \
  --output outputs/encoder-pilot/embeddings.npz \
  --rt-checkpoint checkpoints/esm2_t30_150M_UR50D.pt \
  --rna-checkpoint checkpoints/RNA-FM_pretrained.pth \
  --max-tokens 16384 --precision float16 --warmup-batches 1 \
  --allow-partial-proteins
python scripts/train_baseline.py \
  --pairs data/processed/natural_pairs.jsonl \
  --embeddings outputs/encoder-pilot/embeddings.npz \
  --output outputs/frozen-encoder-run1 \
  --allow-partial-proteins
```

Use an isolated environment with the `gpu` optional dependencies. The ORIX pilot uses the existing read-only Pixi environment’s Python directly plus a project-local wheel overlay for fair-esm 2.0.0, rna-fm 0.2.2 and ptflops 0.7.5; it does not modify that shared environment. The supplied extraction code uses the original model core loaders; it validates explicit local checkpoint existence and the exact pinned official hashes, then reads these trusted legacy checkpoints. It never silently downloads a replacement. It uses only unique input sequences, sorts by length to reduce padding, batches to a padded-token limit, and pools residues while excluding special tokens. Inputs longer than 1,022 residues are rejected rather than truncated. Mixed precision is configurable; nonfinite vectors fail the run. One optional warmup batch is measured separately; no synthetic repeated workload is added to raise utilization.

The embedding sidecar records checkpoint hashes, input hash, model layer, software versions, pooling, batch sizes, device and throughput. Throughput is not GPU utilization. The cluster job must collect per-device `nvidia-smi` measurements, and a long ORIX run is allowed only after the actual workload sustains the required 75% utilization. A small 180-pair inference job may simply be too short to justify any long GPU allocation. Pretraining overlap with held-out sequences remains unaudited.

## Completed frozen-encoder pilot (2 December 2026)

ORIX job 431566 completed in 18 seconds and produced embeddings for 180 RT sequences and 180 RNAs. The frozen ESM-2/RNA-FM ridge model achieved test MRR **0.257**, compared with **0.337** for composition and **0.511** for family lookup, using the same input, partner split, seed and predeclared validation-selected regularization grid. This simple pretrained baseline does not improve the result; no further tuning was performed using test outcomes. [Frozen benchmark receipt](../reports/frozen-association-20261202.json).

The useful synchronized inference and pooling took approximately 0.35 seconds across six real batches. The five two-second GPU telemetry samples ranged from 0% to 7%, so the required sustained 75% utilization was not demonstrated. No long ORIX job was launched. More pairs, a suitably sized workload or a different machine are needed before long GPU work is sensible. The earlier eight-second pilot failed at UUID formatting before inference; that was corrected and preserved in the [execution and utilization receipt](../reports/encoder-pilot-20261202.json).

## Later stages

The next scientific test is a measured RT–RNA exchange matrix, with direct binding distinguished from reverse-transcription activity. Train/validation/test separation must include unseen RTs, unseen RNAs and both unseen, not just random matrix cells. Activity-only retDNN variants belong in a separate fixed-RT activity experiment. Conditional generation and RNA-conditioned protein-binder generation require separate architectures and independent functional validation; neither is implemented by this baseline.

## Phase 2 pretrained conditional RNA-region model

The reviewed rationale, source/checkpoint applicability and claim limits are in
[phase2-model-proposal.md](phase2-model-proposal.md). RNAtranslator is an actual
41.4M-parameter pretrained T5 protein-to-RNA model; it is distinct from the ESM2 /
RNA-FM association head. Model/adapter terms are CC-BY-NC-SA-2.0, separate from the
project code BSD-3-Clause license. `scripts/fetch_rnatranslator.py` stages the
revision-pinned 166-MB artifact and verifies upstream Git/LFS hashes.

Install the `generator` optional dependency group in a dedicated environment.
The tested local overlay uses torch 2.15.0+cpu, transformers 4.49.0, PEFT 0.14.0;
ORIX's read-only Pixi torch 2.10 environment requires its own CPU smoke receipt.
Never interpret a successful local smoke as remote compatibility evidence.

The final model-view input uses a frozen JSON split manifest containing
`pairs_sha256` and an `assignments` mapping from `pair_id` to split, partner
hashes, homology cluster IDs and `evaluation_group`. Preparation verifies this
metadata and split separation before deduplicating exact sequence pairs; source
provenance survives, while conflicting family labels become unknown. Explicit
`--allow-exact-only-development` exists only for old development fixtures.

```bash
python scripts/fetch_rnatranslator.py --output checkpoints/rnatranslator
python scripts/rna_generator.py prepare \
  --pairs data/benchmark/frozen/model_pairs.jsonl \
  --splits data/benchmark/frozen/split_manifest.json \
  --checkpoint checkpoints/rnatranslator --allow-inferred-regions \
  --output data/benchmark/frozen/tokenized
python scripts/rna_generator.py train \
  --prepared data/benchmark/frozen/tokenized --checkpoint checkpoints/rnatranslator \
  --output outputs/generator-protein --condition protein --seed 17 \
  --learning-rates 3e-5 1e-4 --epochs 30 --patience 3 --device cpu
```

Train corresponding `--condition null` and `family` adapters with the same
starting checkpoint, hyperparameter grid and budget. The CLI also supports a
`shuffled` training diagnostic, but the executed study excludes that extra
training control; within-family shuffling remains an evaluation diagnostic.
`family` uses a training-only representative protein for the annotated RNA
family; it is an oracle family control, with unknown/unseen families mapped to a
null condition. `shuffled` uses an unobserved within-family alternative protein;
unassessable records use the null condition and coverage is recorded. No swap is
labeled a measured nonbinder. Freeze the selected hyperparameters before
additional seeds 23 and 41; do not select a seed using the test results.

The selected adapter path is recorded in each run's `training.json`. Use that
path below; omission of `--adapter` evaluates the untouched pretrained model.
Ordinary evaluation refuses an adapter trained with a different prepared data,
split or checkpoint hash. An external source evaluation requires a separately
reviewed implementation; there is no implicit override.

```bash
python scripts/rna_generator.py evaluate \
  --prepared data/benchmark/frozen/tokenized --checkpoint checkpoints/rnatranslator \
  --adapter PATH_FROM_TRAINING_JSON --condition protein --split test --ranking \
  --output outputs/generator-protein-test
python scripts/rna_generator.py generate \
  --prepared data/benchmark/frozen/tokenized --checkpoint checkpoints/rnatranslator \
  --adapter PATH_FROM_TRAINING_JSON --condition protein --split test \
  --candidates 16 --seed 17 --output outputs/generator-protein-samples
```

Recognition reports raw and per-nucleotide conditional log likelihood; the
predeclared primary score is log likelihood per RNA nucleotide. It includes EOS
loss, multiple known positives, reverse retrieval, native-RNA-family macro and
within-family comparisons. Full matrices and per-query records support paired
comparisons; bootstrap units are frozen independent groups. Within-family
protein shuffling compares the same held-out RNAs, and reports uncovered cases.
None of these likelihoods is an affinity measurement.

Generation preserves every sampled output and raw token IDs. Unknown tokens,
unexpected padding before EOS, incomplete termination, invalid alphabets,
duplicates and exact training matches are visible. FASTA and training-reference
FASTA support external nearest-training alignment and CM compatibility scoring;
these external audits must finish before claiming the generation evaluation is
complete. CMs also selected the training RNA regions, so CM compatibility is not
independent proof of binding, function or a full retron precursor.

## Phase 2 nonlinear association head

```bash
python scripts/train_association_head.py \
  --pairs data/benchmark/frozen/model_pairs.jsonl \
  --splits data/benchmark/frozen/split_manifest.json \
  --embeddings data/benchmark/frozen/embeddings.npz --allow-inferred-regions \
  --output outputs/association-head --seed 17
python scripts/score_association_pairs.py --model-run outputs/association-head \
  --pairs data/benchmark/frozen/heldout_pairs.jsonl \
  --embeddings data/benchmark/frozen/embeddings.npz --output outputs/association-rescored
```

The roughly 0.4M-parameter head trains on CPU using frozen encoder features.
Composition ridge, frozen-feature ridge, nearest-partner transfer, family lookup,
RNA-only and tied controls share exactly the same frozen test matrix. Both ridge
penalties are selected separately on validation data. Saved scores, positive
masks, sequence hashes, group IDs and per-query metrics permit independent
re-evaluation; paired MRR confidence intervals resample groups. Repeated sequence
pairs do not increase training weight. Catalog RT families and Mestre clades
have separate labels and coverage counts.


## Executed full-source association study

The frozen full5518 model view contains 1,415 distinct protein–RNA-region pairs:
990 training, 213 validation and 212 test, with 119 independent test groups. All
RNAs are CM-matched regions; proteins are predicted complete coding sequences,
not accession-confirmed full RTs. The shared generator token preparation excludes
no additional records and never truncates sequences.

The primary CPU projection head gives pooled MRR 0.2443 versus family lookup
0.1551 and composition ridge 0.1357, among 210 RNA candidates. Its improvement
over frozen-feature ridge is uncertain. Family-macro MRR is lower than family
lookup (0.2788 versus 0.4202 when averaging RNA families equally), so the pooled
improvement is not uniform across families. Fixed-learning-rate additional
seeds give pooled MRR 0.2702 and 0.2465; all three results are retained without
choosing a best seed. See [the complete seed report](../reports/association-head-seed-summary-20261202.json)
and [the integrated study report](../reports/study-results.md).

Primary generator selection is validation-only: all conditions choose 1e-4.
Validation NLL per nucleotide is 1.39100 for the protein condition, 1.41640 for
the null condition and 1.37892 for the family condition. These are selection
results, not held-out efficacy evidence. The first protein candidate is reused
from the finite pilot rather than retrained. The selection receipts are under
`outputs/generator-selections-full5518-v1`; `scripts/select_generator_trials.py`
verifies identical data/budgets and weight hashes before choosing a candidate.

The completed GPU grid has substantially different utilization by condition:
protein/family training is generally above 80%, while the null model averages
about 48% in sampled training intervals. No long ORIX run is justified by these
measurements. Additional null-model seeds therefore run on CPU; their torch
2.15/float32 backend differs from primary matched torch 2.10/CUDA/BF16 runs and
must be reported as a sensitivity analysis, not an exact numerical replication.

The primary held-out generator comparison is now complete on the same 212 test
pairs. NLL per nucleotide is 2.37218 for the pretrained model, 1.39088 for the
protein adapter, 1.41340 for the null adapter, and 1.37543 for the family adapter
(lower is better). The protein adapter improves over the null condition by
0.02253 nat/nt (group-bootstrap 95% interval 0.01939–0.02567), but the family
condition is better by 0.01544 nat/nt (0.01156–0.01890). Within-family swapping of
proteins worsens protein-adapter NLL by 0.00309 nat/nt (0.00162–0.00456;
208 eligible pairs in 115 groups). This supports a small protein-conditioning
effect on held-out region likelihood; it does not establish binding specificity.
All additional seeds remain in the final panel without selecting a best seed.
See [the independently verified primary comparison](../reports/generator-primary-comparison-20261202.json).

All six additional adapters have now completed held-out likelihood evaluation on
the same inference backend. The direction of the protein-versus-null, protein-
versus-family and within-family swap contrasts is consistent across the three
prescribed runs; the extra null runs retain the training-backend caveat above.
See [the complete comparison](../reports/generator-allseed-comparison-20261202.json).
Independent assessment of all 16,960 primary sampled outputs finds no strict
retron covariance-model match, versus 211 of 212 natural held-out references;
the current generator fails that structural-family criterion.

The independent external set shows a large likelihood improvement after
adaptation but no established retrieval improvement: protein-adapter MRR 0.10911
versus pretrained 0.10274, paired difference 0.00637 with 95% interval
−0.07324–0.08681. See [the external comparison](../reports/external-selected-protein-20261202.json).

Additional fixed-LR seeds use the following finite evaluation command after all
six adapters exist. It checks the frozen prepared manifest, validation-only
learning-rate selection, training seed/condition and uncapped training budget
before scoring; it does not repeat full candidate rankings.

```bash
python scripts/evaluate_generator_replicates.py \
  --prepared data/benchmark/full5518_tokenized_v1 \
  --checkpoint checkpoints/rnatranslator \
  --selections outputs/generator-selections-full5518-v1 \
  --gpu-replicates outputs/generator-replicates-432162/runs \
  --cpu-replicates outputs/generator-replicates-full5518-v1 \
  --output outputs/generator-evaluation-full5518-v1 \
  --device cuda --batch-size 64 --threads 8
```
