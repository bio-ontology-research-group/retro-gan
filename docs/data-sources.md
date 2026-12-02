# First public data release

The first import contains **180 published RNA–RT associations**, of which **8** have accession-level proteins not annotated as partial, **4** have accession-level partial proteins, and **168** use the published reference RT region. It also contains **3,426 fixed-Eco1 RNA activity measurements**, kept separately. These counts were measured from downloaded source files on 2 December 2026; they are not inferred from paper abstracts.

## Reproduce

```bash
python scripts/fetch_public_data.py
# Subsequent verification without network access:
python scripts/fetch_public_data.py --offline
PYTHONPATH=src python -m unittest discover -s tests -p 'test_data*.py' -v
```

The importer stores data under `data/raw` and `data/processed`, outside Git history. `data/source_manifest.json` records URLs, reviewed SHA-256 values and retrieval time. `data/processed/summary.json` records sequence counts and output checksums. A changed download or corrupted cache fails rather than silently replacing a reviewed source. Fetching requires only Python's standard library. The reviewed URL/checksum configuration is packaged in `retro_gan.data/sources.json`.

## Natural associations

The [Retron-Census repository](https://github.com/Shipman-Lab/Retron-Census) contains `retrondb_for_RTDNA_census.csv`, pinned to commit `1953c131cd0d91b79911913a8c4df0800236a647`. This is a reference catalog of **1,928 rows**, but only **180 rows include an ncRNA sequence**. It supplies exact RT accessions, RNA sequence, RT clade, RNA family, system type and host taxonomy. Importing this table does not import the census paper's experimental activity results: the rows are labeled `genomic_association` only.

RT reference sequences come from [Toro's SPIRE pipeline version 1.2.0](https://doi.org/10.5281/zenodo.23235777), file `mestre_1928_refs.fasta`, derived from [Mestre et al.](https://doi.org/10.1093/nar/gkaa1149). Headers have a type prefix before the accession; the accession may itself contain a pipe, such as a PATRIC `fig|` ID. The importer strips only the first prefix. **1,911 of the 1,928 census accessions match exactly**. No version stripping, nearest-neighbor substitution or fuzzy matching is used.

These reference protein sequences are 178–436 amino acids long and are treated as **reference RT regions of unverified full length**. They must not be presented as complete natural RTs. The `protein_scope` field preserves this distinction.

The 12 non-PATRIC accessions among the RNA-bearing rows were recovered from NCBI Protein using versioned accession IDs, with the exact batch URL and downloaded checksum pinned in the source manifest. Eight are not annotated as partial; four explicitly are. `full_length_known=true` means an accession-level protein record without a partial annotation; it is **not an independent biological completeness or function validation**. For the three recovered records also present in the reference FASTA, the reference RT sequence is an exact substring of the recovered sequence. An accession/region conflict aborts import. The other nine recovered records have no matching reference region and are recorded accordingly.

Outputs:

- `natural_pairs.jsonl`: 180 associations with both published RNA and protein sequence. Use only for a clearly labeled, region-based feasibility pilot unless filtering by protein scope.
- `natural_pairs_full_length.jsonl`: the subset of 8 accession-level, not-partial pairs. Too small for strong standalone modeling claims.
- `candidates.jsonl`: the other 1,748 catalog records, with absent partners explicit. These are excluded from paired training.

All 180 RNA sequences and 180 paired protein sequences are distinct by exact sequence checksum. Of 180 records, 115 have a supplied RNA-family label and 65 do not. Raw family spellings, including source inconsistencies, are preserved instead of silently harmonized. Exact sequence uniqueness does not establish evolutionary independence; homology clustering is still required.

RNA is stored in transcript alphabet (T converted to U), without trimming, folding or invented boundaries. `rna_scope=published_ncRNA` and `boundary_confidence=published_annotation_not_independently_validated` describe the evidence. The source table does not provide assembly/contig coordinates; those fields remain null. The absence of a natural association is not a nonbinding observation: all alternative-partner statuses remain `unmeasured`.

## retDNN activity data

The [retDNN repository](https://github.com/Shipman-Lab/retron_ncRNA_ML_libraries/tree/master) stores the data on **master**, not main. Main contained only a license when inspected. The importer pins master commit `e82a3f678ebeb09a21370bc8d5d4fc8113664ba3` and imports the three published CSVs under `Fig2_machine_learning/data/`:

- Train: 2,930 rows.
- Validation: 154 rows.
- Test: 342 rows.

The first two partitions together contain the paper's 3,084 training/validation examples. All 3,426 records go to `activity.jsonl`. The native scale, standard deviation, replicate count and two supplied transformed scores are retained separately. The measurement is msDNA-production enrichment relative to wild type set to 100, **not binding affinity or partner specificity**. The RNA sequence belongs to a measured variant with fixed Eco1 context; the importer does not fabricate an RT sequence for that construct.

The original partition is stored as `published_partition`; `split` remains unset until an explicit evaluation design assigns it. These published partitions are provenance, not a declaration of homology-free evaluation. The archived [Zenodo code release](https://doi.org/10.5281/zenodo.14058431) was identified but is not needed for the checksum-pinned CSV import.

## SPIRE and internal candidates: remaining work

The SPIRE paper reports 540 confident msr/msd assignments, but its downloaded pipeline deposit contains reference proteins, HMMs, thresholds, trees and scripts, **not a readily importable table of 540 paired RNA/protein sequences**. Published supplementary Table S2 lists 1,286 RT candidates in PDF form; the supplement description does not establish a complete RNA sequence mapping. Initial direct supplementary downloads failed. The paper says newly generated covariance models are available on request. We have not equated any of these counts with training pairs or reconstructed arbitrary upstream windows as positives.

The old internal v8.0 context screen has 688 putative retron-associated RNA candidates, but the current export lacks exact locus coordinates and RT sequences and was based partly on generic RT annotations and intergenic repeat heuristics. It is a discovery queue, **not an additional 688 positive pairs**. Any imported internal source must retain this lower evidence tier until retron-specific protein classification, source-coordinate recovery and RNA-boundary validation are complete.

BV-BRC/PATRIC full-protein retrieval returned HTTP 403 during the initial access probe. Most of the 180 public pairs therefore remain region-limited. Recovering full sequences from original assemblies or a supported BV-BRC export is a substantive next data task.

## Checks and terms

The importer rejects invalid sequence alphabets, duplicate FASTA identifiers, duplicate source record IDs across natural/activity records, conflicting recovered RT regions, bad checksums, unknown evidence types and nonfinite measurements. It tests that missing partners cannot enter paired training, natural association cannot become a measured assay or negative label, partial proteins stay partial, and fixed-RT activity stays separate.

Sources retain their original publication and repository terms; public accessibility is not a blanket redistribution license. Raw data, downloaded third-party code and private correspondence are not committed as this project's code. The local literature archive supplies the scientific context; it is not bundled into this package.
# Phase 2 inference and external-source audit

The complete SPIRE harvest is audited separately from the original 180 reference associations. `python -m retro_gan.data.candidate_pairs` accepts completed RNA and exact-RT run directories, preserves every reported candidate edge, and produces a conservative inferred-association subset. Its prespecified thresholds are RT score at least 160 with E-value at most 1e-10; RNA E-value at most 1e-5, at least 80% covariance-model coverage, no truncation, compatible strand and nonoverlap, at most 2,000 intergenic nucleotides, clean predicted CDSs and unambiguous observed proximity. Nearby RT inventory remains incomplete; these are not measured binding labels or confirmed complete RNA precursors.

`python -m retro_gan.data.homology` prepares and runs all-versus-all local alignments without a sequence prefilter, then audits connected groups. The graph, sequence-coverage thresholds, source-contamination safeguards and output hashes are retained. The initial audit does not choose a split. `python -m retro_gan.data.model_view` subsequently collapses exact sequence pairs only after locus-level partitions have been frozen and checked; multiple sources retain their provenance but do not multiply model weight.

The [Buffington supplementary sequence table](https://static-content.springer.com/esm/art%3A10.1038%2Fs41587-025-02879-3/MediaObjects/41587_2025_2879_MOESM3_ESM.csv) supplies 105 putative native RNA–RT pairs and a separate column of engineered RFP-repair RNAs. The importer `python -m retro_gan.data.buffington` requires the exact released CSV checksum, `d68366970378c05b5af9b00be886d76224a196a29b77171303f9353457cf4e62`, and reserves this source for external assessment. The supplied RT sequences are not all established complete proteins, and source independence must be assessed against prior development data and the new SPIRE cohort. Native and engineered RNAs remain separate. The article's Figure 1h reports an exchange experiment, but this table does not supply its numerical matrix; source sequences must not be converted into invented measurements.

