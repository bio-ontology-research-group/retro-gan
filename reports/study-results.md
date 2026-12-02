# Retron RT–RNA modeling study

Status: recognition models trained and evaluated; conditional-generation comparisons and sequence assessment are in progress. All findings below concern computational association, not measured biochemical binding.

## What the recovered data supports

The SPIRE loci linked to the v9.1 deployment catalog yielded 5,518 recovered RT neighborhoods from 4,950 genomes. Conservative RNA-model, protein-quality, strand, boundary and neighborhood checks retained 1,536 locus associations. Exact-pair deduplication and exclusion of groups connected to the reserved published source leave **1,415 unique RT–RNA pairs**, with 990 training, 213 validation and 212 test pairs. The test set contains 119 connected groups and 16 RNA families.

RNA sequences are covariance-model-matched regions with inferred boundaries, not established complete transcripts. Genomic proximity supplies candidate pairing, not an interaction assay. Alternative RT inventories are incomplete; unobserved swaps are not measured nonbinders. Homology, identical partners and source-genome connections are grouped before splitting, using the thresholds in the frozen-data receipt. This excludes the declared local similarity relationships, not all possible evolutionary relatedness. Foundation-model pretraining overlap remains unaudited.

## Recognition results

A two-layer projection model was trained on frozen ESM2 and RNA-FM representations, with hyperparameters selected using validation data. The primary run's mean reciprocal rank (MRR; higher means the native RNA appears nearer the top) is **0.2443**, compared with **0.1551** for family lookup, **0.1898** for a linear model of the same pretrained representations, **0.1357** for a composition model and **0.0282** for tied random ordering among 210 candidate RNAs. The model ranks the native RNA first for 24 of 212 RT queries.

The paired difference from family lookup is 0.0891 MRR, with a group-bootstrap 95% interval of [0.0416, 0.1407]. The difference from the linear pretrained-feature baseline has an interval that includes zero. Three prescribed training seeds give MRR 0.2443, 0.2702 and 0.2465 (mean 0.2537; sample standard deviation 0.0144); no seed was selected by its test result.

This pooled improvement is uneven. Giving each RNA family equal weight yields primary-run MRR **0.2788**, below family lookup's **0.4202**; the other two seeds also remain below that control. Restricting candidates to the query's native RNA family gives MRR **0.2986** versus family lookup **0.1702**, across 208 queries, 115 groups and 12 families. Its advantage over the composition and linear pretrained-feature controls is uncertain: both paired confidence intervals include zero. These are within-family association tests, not demonstrated strain-specific binding.

The primary scores were independently reconstructed from the saved score matrix, including exact tie handling; all 212 positive edges were checked against sequence hashes in the frozen test data. Details and uncertainty are in the association receipts alongside this report.

## Independent published-source diagnostic

After removing groups connected to local training/development data, the published Buffington source contributes 43 native pairs involving 42 RTs, 43 RNAs and 36 independent groups. The unchanged RNAtranslator generator has retrieval MRR **0.1027**, compared with chance **0.1026**, and ranks the native RNA first for one of 42 RTs. Its MRR group-bootstrap 95% interval is [0.0567, 0.1665]. This source uses putative native RNA boundaries, which differ from the CM-matched training regions; its scores are a separate transfer diagnostic.

The validation-selected protein-conditioned adapter reduces external RNA loss from **2.4593 to 1.4242 nats per nucleotide**. The paired improvement is 1.0352, with a 95% group-bootstrap interval of [0.8879, 1.1882]. However, partner-retrieval MRR only changes from **0.1027 to 0.1091**: the paired difference is 0.0064 with interval [-0.0732, 0.0868], and only one of 42 RTs still has its native RNA ranked first. Better RNA likelihood therefore does not establish better partner recognition. This external set was not used to select or tune the adapter.

## Conditional generation

The released RNAtranslator model has been adapted with matched protein, null-input and RNA-family-conditioned controls. Validation-only selection chose learning rate 0.0001 for all three conditions. Their validation losses are respectively 1.3910, 1.4164 and 1.3789 nats per nucleotide; the family-conditioned control performs best on this selection set. Held-out likelihood, same-family protein swaps, all sampled sequences and structural-family consistency are required before reporting the generation outcome. No generated sequence has yet been established to bind an RT, support reverse transcription or provide defense.

## Artifacts and interpretation

The three trained recognition heads, normalizations and complete test score matrices are retained under `outputs/association-head-full5518-v1`, `outputs/association-head-full5518-seed23` and `outputs/association-head-full5518-seed41` (consult the receipts for the exact artifact locations). Code, configuration and small result receipts are versioned; raw data and weights are deliberately outside Git. RNAtranslator-derived adapters retain the checkpoint's CC-BY-NC-SA-2.0 notice, separate from the repository's BSD-3-Clause code license.

The current evidence supports building a useful natural-association dataset and training models on it. It does not yet establish that a more complex learned recognition model adds reliable within-family information beyond simpler sequence controls, or that generated RNAs are functional. A measured RT–RNA exchange matrix, with binding and reverse-transcription activity distinguished, remains the appropriate experimental follow-up.
