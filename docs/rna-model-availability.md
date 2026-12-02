# Released retron RNA models and independent contract review

Checked 2 December 2026. **All 21 published Mestre-derived retron RNA covariance models are publicly distributed by PADLOC-DB and have been downloaded.** This removes the immediate model-availability barrier to screening candidate retron loci. It does not supply the newer Type XI models created for the SPIRE paper, which remain a separate availability question.

## Source and local files

The source is the official [PADLOC-DB repository](https://github.com/padlocbio/padloc-db), pinned to commit [`9e380165633a8d6aef93b5a164cea0f3359bd33f`](https://github.com/padlocbio/padloc-db/tree/9e380165633a8d6aef93b5a164cea0f3359bd33f). Its [CM metadata](https://github.com/padlocbio/padloc-db/blob/9e380165633a8d6aef93b5a164cea0f3359bd33f/cm_meta.txt) attributes every model to Mestre MR and points to the [2020 retron classification paper](https://doi.org/10.1093/nar/gkaa1149). The release notes explicitly state that the retron covariance models used by the PADLOC web server are included. PADLOC-DB distributes the software and data under the MIT license; the license was retained.

Files are under ignored `data/reference/rna_models/`:

- `cm/*.cm`: 21 individual Infernal models.
- `cm_meta.txt`: model identifiers, names, descriptions and attribution.
- `sys/retron*.yaml`: published system definitions for context, not substituted for RNA models.
- `README.md`, `RELEASE.md`, `LICENSE`, `system_info.md`: upstream documentation and terms.
- `manifest.json`, `SHA256SUMS`: exact source URLs and SHA-256 hashes.
- `model-inventory.json`: local format/calibration checks and model metadata.

The reusable fetch command is:

```bash
PYTHONPATH=src python -m retro_gan.data.rna_models
PYTHONPATH=src python -m retro_gan.data.rna_models --offline
```

The checked URL/hash manifest is tracked in `src/retro_gan/data/rna_model_sources.json`. No models were rebuilt from candidate windows, and no authors were contacted.

## What was checked

All 21 files have an `INFERNAL1/a` header, RNA alphabet, a matching metadata name, complete terminator, and the four local/glocal E-value calibration records. Consensus lengths range from 93 to 255 nucleotides. No model has a `GA` gathering threshold, and the CM metadata supplies no model-specific score threshold. These format checks are not an execution test with Infernal; cluster-side `cmstat`/`cmsearch` validation remains necessary.

The names are `Ec107_like`, `OutgroupA`, `OutgroupB`, `TypeIA_IIAI`, `TypeIB1`, `TypeIB2`, `TypeIB2_firmi`, `TypeIC1_IC2`, `TypeIIA2`, `TypeIIA3_firmi`, `TypeIIA3_proteo`, `TypeIIIA1`, `TypeIIIA2`, `TypeIIIA3`, `TypeIV`, `TypeIX`, `TypeV`, `TypeXIIIA_firmi`, `TypeXIIIB_Ne144`, `TypeXIIIC_Mx162`, and `TypeXIII_Mx65`.

This set's size, model names and original attribution agree with the panel described in the SPIRE study. **Exact byte identity to the author's SPIRE working copies has not been established.** In particular, do not silently rename `OutgroupA/B` to SPIRE's clade 11 labels without a verified mapping.

## Statistical and biological interpretation

The official PADLOC [`run-infernal` wrapper](https://github.com/padlocbio/padloc/blob/2afd1d8a730aa899f5c3178c881b697fa3bb5279/etc/bin/run-infernal) uses `cmsearch -Z 10 --FZ 500 --acc --noali` and retains included hits. The `-Z` value is a search-space size in megabases. Searching only a small set of candidate windows with the automatic, much smaller search space can yield deceptively more favorable E-values than genome-scale searches; record and justify the search-space convention before comparing hits across cohorts. A uniform score cutoff copied from protein HMMs is not appropriate for these RNA models.

Preserve model name, coordinates, strand, truncation status, score, E-value and search-space setting for every hit. Recover the corresponding sequence from the same versioned contig, and require a supported nearby retron RT. A CM hit is evidence for a structured RNA family, not proof of binding, a complete precursor boundary or functional msDNA production. Multiple RTs, multiple plausible RNA hits, strand conflicts and contig edges should remain explicit ambiguities. Failure to match these 21 models cannot exclude novel or poorly represented retron RNA families.

## Another available source of paired loci

The [PADLOC RefSeq results](https://padloc.otago.ac.nz/padloc/refseq/) were generated with PADLOC/DB v2.0.0 over RefSeq release 209 and are dated 25 October 2023. Per-genome downloadable CSV files contain the detected system identifier, versioned contig, exact RNA coordinates and strand, covariance model and E-value, and RT protein accession and CDS coordinates. Thus an unambiguous one-RT/one-RNA system can be recovered without downloading an entire genome: retrieve the versioned protein and nucleotide interval from NCBI.

A bounded convenience pilot is implemented as `python -m retro_gan.data.padloc`, with ten previously located result pages, stricter unambiguous same-system/same-contig/same-strand association rules, and no whole-genome downloads. Outputs stay separate in `data/padloc_pilot/`, and the original 180-pair input is unchanged. Its `summary.json` and `source_manifest.json` are authoritative for actual counts, exclusions, access failures and source hashes. The completed pilot recovered **12 locus associations from 10 genomes**, containing **9 distinct RT sequences and 9 distinct RNA sequences**, with zero retrieval failures. All 12 proteins are accession-level records without partial annotations. Models represented are TypeIA_IIAI, TypeIB2 and OutgroupA, so this is a narrow, mostly TypeIA_IIAI sample. The source URLs and reviewed hashes are tracked separately in `src/retro_gan/data/padloc_sources.json`; `--offline` regenerates and checks the cached sources. These are **CM-matched RNA regions**, not independently validated complete precursor transcripts; records preserve this scope. Search-selected examples do not support an estimate of retron prevalence or broad generalization.

## Independent review of the current scientific contract

Read-only review covered the sequence-data schema, baseline model, split construction, retrieval metrics, frozen-embedding adapter, RT HMM scan and locus-recovery code.

The central distinctions are maintained: natural associations and fixed-RT activity remain separate; swapped partners are not asserted to be biochemical negatives; partial/reference RT regions require explicit opt-in; the baseline reports native-association retrieval rather than binding; exact-only splits explicitly disclaim homology generalization; and an arbitrary upstream sequence is not promoted to an ncRNA.

The locus-recovery reverse-complement helper now handles all IUPAC ambiguity symbols, with a regression test. A second review caught partial PADLOC imports replacing verified outputs after a missing or corrupt source; the importer now fails before publishing any normalized output, and tests prove that the previous pairs, summary and source manifest remain unchanged. The source-package ignore rule was also corrected so that the data modules and pinned source manifests enter version control. Public code and report candidates contain no private correspondence or attachments.

The raw `candidate_rt_locus` records are intentionally different from normalized pair records; a future importer must perform explicit evidence and schema conversion, not pass them directly into training. No other serious scientific-contract mismatch was identified in this bounded review; it is not a complete code audit.

## Bounded RNA annotation stage

`scripts/hpc/annotate_retron_rna.py` prepares a shared FASTA database of RT-oriented locus contexts, verifies the 21 model hashes against the downloaded source manifest, then invokes Infernal without a shell. `--stage prepare` needs no Infernal executable; `--stage parse --tblout FILE` reads results against hash-verified prepared inputs and explicitly marks the external search execution as unverified. The default full run records the exact command and executable hash.

The [upstream Infernal manual](https://github.com/EddyRivasLab/infernal/blob/master/documentation/man/cmsearch.man.in) confirms defaults of reporting E ≤ 10 and inclusion E ≤ 0.01; the script makes both explicit alongside PADLOC's `-Z 10 --FZ 500 --acc --noali`. All reported hits remain available, including questionable or truncated hits. Each hit retains the model/source hashes, scores, strand, context and genomic coordinates, and oriented RNA segment. Coordinate tests cover both RT strands and both hit strands. Duplicate and overlapping regions from separate contexts, and multiple nearby pilot RTs, remain ambiguity flags. The nearby RT inventory is explicitly incomplete, and every hit remains ineligible as a training positive pending independent RT confirmation and pairing review.

For larger pooled databases, pass `--z-mb auto`. Infernal's upstream manual defines effective search space as **twice the total target nucleotides**, because both strands are searched. Auto therefore selects `max(10, 2 × target_bases / 1,000,000)` megabases. The 100-locus pilot retains 10 Mb (1,926,739 target bases; 3.853478 Mb effective search), while 100 million target bases require 200 Mb. Explicit numeric settings remain available but are rejected if smaller than the actual effective search space; there is no undersized override. Preparation and run metadata record target bases, strand factor, effective size, requested setting, chosen size and convention. Overlapping contexts still count separately because each is searched separately. The 500 Mb filter setting is unchanged.
