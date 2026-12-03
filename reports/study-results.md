# Retron RT–RNA modeling study

The earlier recognition and protein-conditioned RNA study completed all three prescribed training runs with independent sequence and numerical checks. Its findings concern computational association. The current joint sequence and structure study is tracked in the [joint-design results](joint-codesign-control-results.md).

Protein-conditioned RNA generation already has a published precedent in [RNAtranslator](https://pmc.ncbi.nlm.nih.gov/articles/PMC12510665/), whose released checkpoint is adapted here. [retDNN code and data](https://github.com/Shipman-Lab/retron_ncRNA_ML_libraries/tree/master) address retron RNA activity with a fixed RT; that endpoint is kept separate from cross-RT partner recognition. Verified model choices and other relevant approaches are documented in [the model proposal](../docs/phase2-model-proposal.md). The separate literature archive in the sibling `gspa/retron-literature` directory contains saved full text for 41 of 45 indexed references; its README documents the four unsuccessful retrievals and the private-correspondence boundary.

## What the recovered data supports

The SPIRE loci linked to the v9.1 deployment catalog yielded 5,518 recovered RT neighborhoods from 4,950 genomes. Conservative RNA-model, protein-quality, strand, boundary and neighborhood checks retained 1,536 locus associations. Exact-pair deduplication and exclusion of groups connected to the reserved published source leave **1,415 unique RT–RNA pairs**, with 990 training, 213 validation and 212 test pairs. The test set contains 119 connected groups and 16 RNA families.

RNA sequences are covariance-model-matched regions with inferred boundaries, not established complete transcripts. Genomic proximity supplies candidate pairing, not an interaction assay. Alternative RT inventories are incomplete; unobserved swaps are not measured nonbinders. Homology, identical partners and source-genome connections are grouped before splitting, using the thresholds in the frozen-data receipt. This excludes the declared local similarity relationships, not all possible evolutionary relatedness. Foundation-model pretraining overlap remains unaudited.

## Recognition results

A two-layer projection model was trained on frozen ESM2 and RNA-FM representations, with hyperparameters selected using validation data. The primary run's mean reciprocal rank (MRR; higher means the native RNA appears nearer the top) is **0.2443**, compared with **0.1551** for family lookup, **0.1898** for a linear model of the same pretrained representations, **0.1357** for a composition model and **0.0282** for tied random ordering among 210 candidate RNAs. The model ranks the native RNA first for 24 of 212 RT queries. Family lookup uses catalog RT-family labels and training RNA-family frequencies; it is distinct from the generator control that receives the true RNA family.

The paired difference from family lookup is 0.0891 MRR, with a group-bootstrap 95% interval of [0.0416, 0.1407]. The difference from the linear pretrained-feature baseline has an interval that includes zero. Three prescribed training seeds give MRR 0.2443, 0.2702 and 0.2465 (mean 0.2537; sample standard deviation 0.0144); no seed was selected by its test result.

This pooled improvement is uneven. Giving each RNA family equal weight yields primary-run MRR **0.2788**, below family lookup's **0.4202**; the other two seeds also remain below that control. Restricting candidates to the query's native RNA family gives MRR **0.2986** versus family lookup **0.1702**, across 208 queries, 115 groups and 12 families. Its advantage over the composition and linear pretrained-feature controls is uncertain: both paired confidence intervals include zero. These are within-family association tests, not demonstrated strain-specific binding.

The primary scores were independently reconstructed from the saved score matrix, including exact tie handling; all 212 positive edges were checked against sequence hashes in the frozen test data. Details and uncertainty are in the association receipts alongside this report.

## Independent published-source diagnostic

After removing groups connected to local training/development data, the published Buffington source contributes 43 native pairs involving 42 RTs, 43 RNAs and 36 independent groups. The unchanged RNAtranslator generator has retrieval MRR **0.1027**, compared with chance **0.1026**, and ranks the native RNA first for one of 42 RTs. Its MRR group-bootstrap 95% interval is [0.0567, 0.1665]. This source uses putative native RNA boundaries, which differ from the CM-matched training regions; its scores are a separate transfer diagnostic.

The validation-selected protein-conditioned adapter reduces external RNA loss from **2.4593 to 1.4242 nats per nucleotide**. The paired improvement is 1.0352, with a 95% group-bootstrap interval of [0.8879, 1.1882]. However, partner-retrieval MRR only changes from **0.1027 to 0.1091**: the paired difference is 0.0064 with interval [-0.0732, 0.0868], and only one of 42 RTs still has its native RNA ranked first. Better RNA likelihood therefore does not establish better partner recognition. This external set was not used to select or tune the adapter.

## Conditional generation

The released RNAtranslator model has been adapted with matched protein, null-input and RNA-family-conditioned controls. Validation-only selection chose learning rate 0.0001 for all three conditions. The primary held-out results are:

| Model | RNA loss, nats/nt ↓ | Partner rank, MRR ↑ | Valid samples / 3,392 |
| --- | ---: | ---: | ---: |
| Unchanged pretrained | 2.3722 | 0.0281 | 3,381 |
| Protein conditioned | 1.3909 | 0.0352 | 3,392 |
| No protein input | 1.4134 | 0.0280 | 3,389 |
| RNA family supplied | 1.3754 | 0.0520 | 3,388 |

Loss is mean negative log-likelihood per RNA nucleotide, including the end token, over 212 test pairs. Partner ranking uses the same 210 candidate RNAs as the recognition benchmark; tied chance MRR is 0.0282. The RNA-family input is an oracle control: it is given the native RNA family, which would not necessarily be known at inference.

Protein conditioning improves loss over the no-protein control by **0.0225 nats/nt**, with a paired group-bootstrap 95% interval of [0.0194, 0.0257]. It is worse than the RNA-family oracle by **0.0154 nats/nt**, interval [0.0116, 0.0189]. Substituting another RT from the same family worsens loss by only **0.0031 nats/nt**, interval [0.0016, 0.0046], across 208 eligible pairs and 115 groups. This supports a small computational conditioning effect, but the generator's partner ranking remains weak. Phylogenetic or compositional correlations can contribute to this effect; it does not isolate biochemical binding specificity. Intervals are nominal pointwise intervals, not adjusted for multiple comparisons.

The two additional prescribed runs give protein-over-null gains of **0.0325 and 0.0294 nats/nt**, and same-family RT-shuffle effects of **0.00523 and 0.00538 nats/nt**. The RNA-family oracle remains better by **0.00596 and 0.00849 nats/nt**. All corresponding nominal paired intervals exclude zero in the same directions. No best-performing seed was selected. All ten held-out evaluations use the same A100/Torch/BF16 inference environment. The two additional null models trained on CPU/full precision rather than the GPU/mixed precision used for the other adapters; these runs therefore measure seed-plus-training-backend sensitivity, not isolated seed variation. Full comparisons and receipts are in [the final seed panel](generator-allseed-comparison-20261202.json).

Because this effect is small, the unchanged primary adapter was independently rescored on CPU with full precision, using the same Torch version and frozen data. The mean effect remains **0.00314 nats/nt**, interval [0.00173, 0.00467], versus 0.00309 in the original GPU calculation. Seven of 208 individual pair effects change sign, so tiny per-pair differences are numerically sensitive even though the average effect persists. This is a CPU/precision sensitivity check, not a new model or a pure precision-only intervention.

All **16,960 sampled outputs** were retained across pretrained, protein, null, family and shuffled-protein conditions. This predefined sampling assessment uses the primary adapters; the other training runs were evaluated by likelihood without additional sampling. Independent decoding verifies the raw token IDs against the pinned tokenizer. Nineteen outputs fail completeness/validity checks, including one empty sequence; these remain in the denominator. None exactly matches a training RNA, but exact nonidentity alone does not establish meaningful novelty.

**Generation fails the predefined retron structural-family criterion.** Across all five conditions, **zero of 3,392 outputs per condition** passes a forward, untruncated retron covariance-model match with E-value ≤0.00001 and at least 80% model coverage. In contrast, **211 of 212 natural held-out RNA references** pass. Searches use all 21 pinned models and the same pooled statistical search space, including shuffled sequence controls. Some weak/reported hits remain in the raw output; they are not promoted to passing matches. These covariance models also selected the natural training regions, so their agreement is a consistency diagnostic, not independent experimental validation.

Independent alignment finds no generated top match with at least 90% identity covering at least 80% of both generated and training RNAs, and no exact training sequence or reverse-complement copy. For protein-conditioned outputs, the median top local match covers only **6.8% of the generated sequence and 7.2% of its training counterpart**. These short matches must not be reported as high full-sequence similarity. The search reports the best local alignment by bit score, not a certified global nearest neighbor; absence of extensive copying is not evidence of useful RNA novelty.

No generated sequence has been established to bind an RT, support reverse transcription or provide defense. Valid RNA strings, improved likelihood and a small protein-conditioning effect do not overcome the failed retron structural-family check.

## Artifacts and interpretation

The three trained recognition heads, normalizations and complete test score matrices are retained under `outputs/association-head-full5518-v1`, `outputs/association-head-full5518-seed23` and `outputs/association-head-full5518-seed41` (consult the receipts for the exact artifact locations). Code, configuration and small result receipts are versioned; raw data and weights are deliberately outside Git. RNAtranslator-derived adapters retain the checkpoint's CC-BY-NC-SA-2.0 notice, separate from the repository's BSD-3-Clause code license.

The supplied packager, `scripts/build_study_bundle.py`, writes the local portable bundle to `outputs/delivery/retron-study-v1`. Its allowlist includes three trained heads, all 12 generator trial adapters (nine selected-condition runs and three unused learning-rate candidates), derived frozen inputs, cached recognition embeddings, all sampled sequences, score matrices, independent assessments, licenses and reproduction instructions. It excludes private correspondence, raw genomes and foundation-model weights; the pinned RNAtranslator checkpoint has a supplied fetch script. Every included file has a size and SHA256 entry, and original receipts remain unchanged. The final validation suite passes **112 tests and 19 subtests**; saved-head inference and primary score matrices were also independently checked against the frozen pair hashes.

The current evidence supports building a useful natural-association dataset and training models on it. It does not establish that the more complex recognition head adds reliable within-family information beyond simpler sequence controls. The current adapted generator fails the tested retron structural-family criterion and is not a validated retron-design system. A measured RT–RNA exchange matrix, with binding and reverse-transcription activity distinguished, remains the appropriate experimental follow-up.
