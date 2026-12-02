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
