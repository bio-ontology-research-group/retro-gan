# Launch and validation report

2 December 2026. Design and integration review by Astra; implementation delegated to three agents covering data, models and cluster pipelines. This records a project launch and initial feasibility results, not completion of retron specificity modeling or generation.

## Reproducible public data

The source-pinned importer produces 180 natural associations, 1,748 incomplete reference records and 3,426 fixed-Eco1 RNA activity measurements. Of the natural pairs, 168 use reference RT regions, four use accession-annotated partial proteins and eight use accession-level proteins without partial annotations. The latter status is not experimental proof of complete functional enzymes.

The reviewed natural-pair JSONL checksum is `75e1c9a3ee505737c7fc7936cbe87abd66e555d1d77a1563f7478cf983380924`. The parent independently reran source verification and normalization with `scripts/fetch_public_data.py --offline`; all six initial sources matched their pinned hashes. Activity measurements remain separate and their published partitions are retained only as source provenance.

## Initial CPU association benchmark

The parent independently reproduced the benchmark in `outputs/validated-cpu-association-20261202/`. A fixed seed split 180 exact partner components into 126 training, 27 validation and 27 test pairs. No exact RT or RNA sequence crosses those partitions. Close homologs were not excluded, and all complete/partial/reference protein scopes were explicitly permitted for this feasibility run.

Each held-out RT was ranked against 27 held-out RNAs. Mean reciprocal rank averages the reciprocal position of the first observed native partner; larger is better. Unobserved partners are not treated as measured nonbinders.

| Predictor | Mean reciprocal rank | Interpretation |
|---|---:|---|
| Learned composition model | 0.3372 | Initial association baseline |
| Nearest training RT transfer | 0.2798 | Similarity control |
| Family-annotation lookup | 0.5108 | Stronger family control |
| Protein-only tied ranking | 0.1441 | Chance ordering |
| RNA-only training mean | 0.1441 | Partner-independent control |

The learned model does not beat the family control. There is no evidence here for a model that learns biochemical specificity beyond family association. A within-RNA-family diagnostic has 16 queries and only two to four candidates per query; its high rank score must not be presented as a specificity result. The family control also assumes annotations are available for test partners, so its role is to expose how much the task can be explained by family information.

Frozen ESM-2/RNA-FM mean-pooled features were subsequently tested with the same split assignments, input checksum and predeclared regularization grid. Their ridge scorer achieved **0.2568 mean reciprocal rank**, below both the composition scorer and the family control. The parent checked that the split files were byte-identical and the data hashes matched. No hyperparameters were changed in response to the test result. [CPU receipt](../reports/cpu-association-20261202.json), [frozen-feature receipt](../reports/frozen-association-20261202.json), [ORIX execution and utilization](../reports/encoder-pilot-20261202.json).

## Code validation

Validation covers accession-version matching, missing partner handling, source corruption, sequence hashes, reference/full-protein conflicts, forbidden negative labels, finite measurements, transitive partner-cluster leakage, unsupported splits, multiple positives, exact and near-tied ranking, token batching, domain-only filtering, coordinate boundaries, strand handling and translation flags. Tests use local temporary directories, not `/tmp`.

Initial integrated validation passed **54 tests and 19 subtests**. The subsequent pretraining integration review passed **88 tests and 19 subtests**, including an actual pretrained RNAtranslator CPU update, checksum-verified adapter reload and equivalent likelihood after reloading. The source archive includes the HPC scripts required by its tests and reproduction commands, and the wheel contains all three pinned source manifests. Neither archive includes raw datasets or checkpoints.

The source distribution and wheel build successfully; package data includes the pinned source manifests. Model adaptation and retrieval use training-only fitted statistics and validation-only hyperparameter selection. Final test performance was inspected for assessment, not used to tune the model. Independent review also caught a recursive artifact-ignore rule that would have omitted the data package from Git, and a PADLOC importer failure path that could replace a validated output with partial records. Both were corrected before publication.

## Cluster launch

Shaheen CPU calibration reproduced the released RT HMM thresholds exactly: all 1,928 reference proteins were significant, with 1,733 at or above 160 bits and 195 below that threshold. Both tiers are retained in discovery outputs. The v9.1-linked representative FASTA is screened as a candidate-discovery stage; individual loci still require sequence recovery and RNA annotation.

The initial cluster job failed during shared-environment startup before Python emitted output. A project-specific mount of only the required software image passed calibration on the same shared-node class, and the corrected catalog scan was launched. Its original failure mechanism remains unproven; it is not reported as an out-of-memory failure. Exact job IDs, input paths, source hashes and subsequent states are recorded in `configs/hpc/` and the cluster inventory.

The corrected full scan completed on **1,767,314 representative proteins**: 313 passed the E-value threshold, including **82 at or above 160 bits** and 231 significant lower-score candidates. Joining the higher-score families to four SPIRE gene-index shards recovered **5,518 distinct candidate genes in 4,950 genomes, representing 81 of those families**. Family membership is not proof that every member is a retron; exact proteins need rescoring.

This first screen covers the deployment representative FASTA, not every gene in the larger planetary index; the separate 350,000-dark-family set was not independently screened in this launch.

The deterministic extraction pilot recovered all **100 loci from 93 genomes and 38 families**, including 1,926,739 nucleotides of RT-oriented context. No internal stops, ambiguous translations or indexed-length mismatches were found. Two contig-edge calls, one missing terminal stop and one nonstandard start were flagged. RT-oriented genomic context remains candidate context, not a supplied RNA label. All 21 released Mestre-derived RNA covariance models were obtained from PADLOC-DB. The 100-locus annotation pilot completed using the published 10 Mb statistical search-space convention. It found 70 included RNA regions in 60 contexts; independently rescoring exact RTs retained 95 of 100 above the RT score cutoff. Requiring an included, same-strand, non-CDS-overlapping, nontruncated RNA region and a high-scoring exact RT leaves 57 regions in 50 contexts. Of those contexts, 43 have one qualifying region and seven have two. Nearby RT inventory remains incomplete, and none is automatically promoted into a confirmed binding pair or complete transcript.

The full extension has now completed: exclusive Shaheen job 16392840 recovered all **5,518 loci from 4,950 genomes**, with no missing genomes, and completed RNA annotation plus exact-RT rescoring in the same allocation. It finished successfully in 22 minutes 6 seconds. The RNA search covered 78,454,840 context nucleotides, with the two-strand statistical search size set to 156.90968 Mb. It found 2,912 included regions in 2,492 contexts; 5,318 exact RTs passed the score cutoff and 200 remained significant below it.

Earlier shared-node runs were terminated by interference consistent with the installed job epilog: it waits 20 seconds, then kills all processes belonging to the finishing job's user on that node. Four independent same-user completion/termination timelines match this behavior. A quiet-node convention did not prevent a brief unrelated job being scheduled alongside the harvest; scheduler-enforced exclusive allocation did. Full provenance and preserved failure evidence are in the cluster inventory and `configs/hpc/full-harvest-20261202.json`.

The prespecified stricter association audit retained **1,536 locus associations, representing 1,525 exact sequence pairs across 17 RNA families**. After withholding overlap with the reserved external source, 1,415 unique pairs remain in the main model cohort. The parent froze **990 training, 213 validation and 212 test pairs**, with 507, 117 and 119 independent groups respectively. Components touching earlier development data are training-only. All sequences fit both frozen encoders and RNAtranslator without truncation. The frozen data receipt is `reports/frozen-data-20261202.json`; RNA scope remains CM-supported region, not complete transcript or measured binding.

A separate public PADLOC convenience sample recovered 12 accession-level RT/CM-RNA associations from 10 genomes, representing nine distinct RT sequences and nine distinct RNA regions. These are stored separately from the original 180-pair benchmark. They span only three model families and do not constitute a broad test set; the RNA regions are not established complete precursors.

The ORIX CPU checkpoint-loading test completed successfully. The corrected one-H200 pilot then completed in 18 seconds, producing embeddings for 180 distinct RT sequences and 180 distinct RNAs. It used real finite work and device-specific telemetry; no repeated synthetic workload was added. Useful synchronized forward/pooling work was only about 0.35 seconds, so this workload is too small to establish sustained utilization or justify a long ORIX allocation. The GPU was released, and no further GPU jobs were queued. An earlier telemetry UUID-format error was corrected before inference; its failed receipt is retained.

The expanded frozen cohort now supports the requested exploratory recognition and conditional RNA-region experiments. ORIX CPU compatibility for RNAtranslator passed, and the first finite real-training pilot has been submitted. These experiments do not establish biochemical specificity or functional generation.

## Outstanding scientific work

Complete the predeclared recognition and conditional RNA-region model comparisons on the frozen benchmark, then assess generated sequences and the reserved external source without using either for model selection. A measured cross-reactivity benchmark is still needed to establish biochemical specificity. RNA generation and RNA-conditioned protein design remain distinct tasks, and functional claims require independent experiments.
