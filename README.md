# retro-gan

Reproducible retron RNA–reverse-transcriptase datasets, trained association models and evaluated conditional RNA-generation experiments. The completed study finds useful pooled association ranking and a small protein-conditioning effect, but none of the sampled RNAs passes the predefined retron structural-family check. No model or generated RNA has experimentally validated binding or function.

The active study develops **joint RT–RNA sequence–structure generation**, with mandatory comparisons against unchanged RFdiffusion3NA and RFD4-Proteina models plus the [published protein-redesign stage](docs/ligandmpnn-cascade-audit.md). Separate development pilots generated both sequences and coordinates with [RFD3NA](reports/joint-codesign/rfd3na-parent-pilot-review-432998.json) and [RFD4 on CPU](reports/joint-codesign/rfd4-cpu-parent-review-433143.json). [CPU adapter checks](reports/joint-codesign/rfd4-adapter-roundtrip-433122.json) verified an update, exact restart and reload; these are software tests, not retron training. [Original LigandMPNN](reports/joint-codesign/rfd3na-ligandmpnn-433239-parent-review.json) changed 61 of 80 protein residues while preserving RNA and protein-backbone coordinates; incompatible original sidechains were removed. These pilots establish neither RT identity nor binding. Catalog-scale adaptation and the full matched benchmark remain unfinished. See the [joint study protocol](docs/joint-codesign-protocol.md).

The supplementary adapter trained on previously exposed observed fragments and produced two verified Eco8 joint structures and four independently generated monomers. On the Eco8 group withheld from adaptation, combined reconstruction loss fell from 50.51618 to 50.43722 while RNA latent loss rose from 42.21553 to 42.23489. These diagnostics do not establish binding or activity. [Supplementary results](reports/joint-codesign-control-results.md)


Natural partners are inferred associations. Other combinations are unmeasured, not presumed nonbinders. RNA activity with a fixed RT is a separate task from recognizing different RT–RNA partners.

## Interim joint adapter

The [model card](docs/joint-adapter-model-card.md) records the selected fragment adapter, its exact base model and the current benchmark limits. A local checkout with the finalized receipts and weights can build and verify the bundle.

```bash
python scripts/build_joint_adapter_bundle.py build
python scripts/build_joint_adapter_bundle.py verify outputs/joint-adapter-delivery-v1 \
  --manifest-sha256 c9e6c9ef20cd08a3aff12dee33c6c507f6aca47a95c54139b955e17e62585ca9
```

The local transfer archive is `outputs/joint-adapter-delivery-v1.tar.gz`. [Archive checksum and size](reports/joint-codesign/joint-adapter-delivery-archive.json)

## Start here

- [Scientific design and acceptance gates](DESIGN.md)
- [Current study results and uncertainty](reports/study-results.md)
- [Public data sources and limitations](docs/data-sources.md)
- [Model and evaluation details](docs/models.md)
- [Joint protein–RNA model delivery and inference](docs/experimental-generation-execution-plan.md)
- [Cluster inventory and catalog provenance](docs/cluster-inventory.md)
- [Launch and validation report](docs/launch-report.md)

The main catalog cohort contains **1,415 unique candidate pairs**, split into 990 training, 213 validation and 212 test pairs after similarity grouping and published-source exclusions. Three trained recognition runs improve pooled partner ranking over family lookup, but equal weighting of RNA families reverses that comparison; improvement over simpler sequence controls remains uncertain. See the results report for the actual comparisons and confidence intervals.

The initial public development set contains 180 natural pairs: 8 accession-level proteins without partial annotations, 4 accession-level partial proteins and 168 reference RT regions of unverified completeness. A separate table contains 3,426 [retDNN activity measurements](https://github.com/Shipman-Lab/retron_ncRNA_ML_libraries/tree/master). These counts are reproducible from pinned source checksums. They do not establish 180 intact experimentally verified binding complexes.

## Initial public-data reproduction

Python 3.10 or later is required. With `uv` installed:

```bash
uv sync --extra test
uv run python scripts/fetch_public_data.py
uv run --extra test pytest -q
uv run --extra model python scripts/train_baseline.py \
  --pairs data/processed/natural_pairs.jsonl \
  --output outputs/cpu-association \
  --allow-partial-proteins
```

The explicit partial-protein flag permits a reference/domain-containing feasibility run. Without it, only proteins marked complete by their accession annotation are eligible; the current eight pairs are insufficient for the default split and the benchmark refuses to proceed. Source verification can be repeated without network access using `scripts/fetch_public_data.py --offline`.

The first CPU benchmark splits 180 pairs into 126 training, 27 validation and 27 test pairs without exact RT or RNA reuse. It does **not** exclude close homologs. Its learned composition model scores below the family-annotation control, so it does not yet establish recognition beyond family information. See the validation report before interpreting any within-family metric: those candidate sets currently contain only two to four RNAs.

## Cluster execution

Shaheen III runs CPU catalog screening and locus recovery through Slurm. ORIX is reserved for useful GPU computation after inputs and checkpoints have been staged. Cluster-specific commands, account limits and paths are documented in the inventory; do not run compute directly on login nodes or reuse another project's output directories.

Recognition heads use frozen pretrained protein and RNA encoders. Conditional generation adapts the released RNAtranslator checkpoint; it is not a reproduction of every state-of-the-art architecture. A short utilization pilot must precede any long ORIX run, and small workloads must not be repeated merely to inflate GPU utilization. Current model preparation, training and inference commands are in [the model documentation](docs/models.md).

## Repository and data policy

Code, reviewed configuration, tests and small validation receipts belong in Git. Raw datasets, checkpoints, embeddings, model outputs and logs live under ignored directories. Private email, project slides and the literature PDF archive are not part of this code repository. The literature archive remains in the sibling GSPA workspace at `retron-literature/`.

Project code is BSD-3-Clause. Source datasets and pretrained models retain their own licenses and attribution requirements; this repository's license does not relicense them.
