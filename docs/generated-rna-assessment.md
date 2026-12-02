# Independent assessment of generated RNA regions

`assess_generated_rna.py` compares every sampled output across explicitly labelled generation runs. It preserves invalid, unfinished and inconsistent records; it does not rerank or select candidates. These diagnostics assess sequence validity, resemblance to training RNA and retron RNA model consistency. They do not establish RT binding, reverse transcription, complete precursor boundaries or biological function.

## Inputs and contract

Each `--run LABEL=DIRECTORY` supplies `generated.jsonl`, `targets.jsonl`, `training_rnas.fasta` and `metrics.json` emitted by `rna_generator.py generate`. All runs must have identical prepared manifests, training FASTA hashes and target RT/family/native-reference cases. Sampling counts must match the declared number per target; omitted outputs or extra selected samples are rejected. Labels distinguish sample identifiers repeated across model variants.

Token flags are independently recomputed from raw token IDs, using the verified pinned RNAtranslator tokenizer: PAD/decoder-start 0, EOS 1, unknown 2. Its tokenizer JSON SHA-256 is `d303b8a792b39ec961e44785c71f245dbb477f8327f68b222f0ede51773af901`; the checkpoint revision and provenance hash must match the reviewed generation source. The assessment hashes the actual tokenizer JSON before loading its vocabulary and independently decodes every token ID, including merged BPE tokens. The pinned JSON has no decoder transform: special tokens are skipped, vocabulary strings are joined, and the reviewed RNA alphabet map is applied. Out-of-vocabulary IDs and any exact mismatch with the supplied RNA string invalidate the output; the decoded string and error remain recorded. Token/string mismatches remain in the output denominator but are unassessable for sequence searches and do not produce shuffled controls. A flag discrepancy makes that output invalid rather than repairing its source record. The raw record, recomputed flags and discrepancies remain available. Alphabet-valid unfinished strings are still searched and reported separately from valid complete generation outputs.

The default tokenizer path is `checkpoints/rnatranslator/rna_tokenizer/tokenizer.json`; `--rna-tokenizer` can select another location only if its hash matches the pinned file.

All supplied `known_native_RNAs` are included once per target case. Older target files can supply one declared representative, explicitly labelled `representative_only_legacy_format`; this does not imply coverage of every native RNA. Every native sequence and alphabet-valid generated string receives one deterministically seeded mononucleotide shuffle, preserving exact length and base composition (including GC). Unchanged shuffles are flagged, never resampled until they become different.

## Searches

All generated strings, native references and shuffled controls form **one pooled CM search** against the same 21 SHA-pinned PADLOC/Mestre models. Statistical search space is `max(10, twice the actual pooled bases / 1e6)` Mb; filter search space is `max(500, Z)` Mb. Reporting and inclusion thresholds are respectively E=10 and E=0.01. All reported hits retain orientation, model coordinates, model coverage, truncation, bit score and E-value.

The stricter diagnostic requires an included forward-strand, untruncated hit with E≤1e-5 and model coverage ≥80%. Rates are reported for any model and the expected RNA family, with unknown families explicit, for all outputs and complete valid outputs. Because training RNA regions were themselves selected by these CMs, these rates describe **structural consistency**, not independent validation.

MMseqs searches every pooled query against the complete training RNA collection with no prefilter or identity cutoff, permissive E-value reporting and both orientations. The top **reported local alignment by bit score** retains identity, both sequence coverages, endpoints, E-value and orientation. Exact matches and exact reverse complements are separate fields. A reverse-complement match is relevant to resemblance/leakage but is not biological identity of an RNA. No-hit results remain explicit and do not certify novelty or globally minimal similarity. The full raw alignment TSV is retained; parsing streams it to avoid retaining the exhaustive table in memory.

## Running locally

The implementation uses CPU tools only. The copied Infernal 1.1.5 binary is under ignored `outputs/tools/infernal-1.1.5/cmsearch`; its SHA-256 matches the previously validated Shaheen executable, `8cc3a5719093ca8cc97a5f359a184c288fbdee3f01d0f383dcf17abf48081a99`. It was copied read-only from the SquashFS software image, without mounting or modifying shared software. Local dynamic libraries resolve and `cmsearch -h` confirms 1.1.5. MMseqs is already installed locally. Commands, executable hashes, versions, input hashes and raw output hashes are recorded per run.

```bash
PYTHONPATH=src .venv/bin/python scripts/assess_generated_rna.py \
  --run pretrained=outputs/generation_pretrained \
  --run adapted=outputs/generation_adapted \
  --run null=outputs/generation_null \
  --run family=outputs/generation_family \
  --models data/reference/rna_models \
  --output outputs/assessment_all_variants \
  --threads 8 --seed 17
```

Use a fresh output directory. Separate `--stage prepare`, `--stage run` and `--stage parse` support review and reparsing of preserved results. Long full assessments on the workstation should run as a persistent background tool session or detached process with a project-local log. The earlier successful tool smoke used a clearly labelled synthetic repetitive sequence and is not a scientific generation result; it predates the stricter token/string roundtrip check.

## Completed primary assessment, 2 December 2026

All five fixed generation conditions were assessed together: 16,960 sampled outputs,
212 native references and 17,171 composition-preserving shuffled controls. The one
empty generated string remains in the denominator but cannot be searched. All raw
token IDs decode exactly to the recorded RNA strings; 19 incomplete or otherwise
invalid samples remain in the results. The pooled two-strand search space is
10.220684 Mb, with 21 pinned models and 961 distinct training RNA references.

**None of the 16,960 generated candidates passes the strict CM diagnostic**, compared
with 211 of 212 native references. No shuffled control passes. Seven pretrained
samples have included CM hits, but these fail the stricter coverage/E-value/
orientation/truncation diagnostic. Thus successful generation of valid strings
does not yet demonstrate learned retron RNA structure.

Reported local matches to training RNA are generally short. For the protein-conditioned
model, the median identity is 85.7%, but median query and training coverages are
only 6.85% and 7.21%; these are not whole-sequence similarity estimates. No generated
top reported alignment reaches 90% identity with 80% coverage of both sequences.
Zero exact training matches or reverse-complement matches does not certify novelty.

The searches and result parsing completed in approximately 377 seconds on the
workstation, excluding input preparation; this duration uses preserved artifact
timestamps. All raw results are retained in `outputs/generator-assessment-full5518-v1`.
The compact tracked report is `reports/generated-rna-independent-assessment-20261202.json`.

Tests cover source-contract mismatches, missing sampled candidates, all-native coverage, exact shuffle composition, invalid/EOS/token discrepancies, CM coordinate/orientation/model-coverage validation, MMseqs coverage mismatches and best-hit orientation, and explicit no-hit/unassessable output retention.
