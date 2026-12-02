# retro-gan

Reproducible retron RNA–reverse-transcriptase datasets and association benchmarks, leading toward measured compatibility prediction and conditional design. The first milestone is data recovery and validated baselines; this repository does not yet contain a validated generative model.

Natural partners are inferred associations. Other combinations are unmeasured, not presumed nonbinders. RNA activity with a fixed RT is a separate task from recognizing different RT–RNA partners.

## Start here

- [Scientific design and acceptance gates](DESIGN.md)
- [Public data sources and limitations](docs/data-sources.md)
- [Model and evaluation details](docs/models.md)
- [Cluster inventory and catalog provenance](docs/cluster-inventory.md)
- [Launch and validation report](docs/launch-report.md)

The initial public data contains 180 natural pairs: 8 accession-level proteins without partial annotations, 4 accession-level partial proteins and 168 reference RT regions of unverified completeness. A separate table contains 3,426 retDNN activity measurements. These counts are reproducible from pinned source checksums. They do not establish 180 intact experimentally verified binding complexes.

## Local reproduction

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

The GPU reference baseline uses frozen pretrained protein and RNA encoders. It is distinct from a state-of-the-art retron-specific model. A short utilization pilot must precede any long ORIX run, and small workloads must not be repeated merely to inflate GPU utilization.

## Repository and data policy

Code, reviewed configuration, tests and small validation receipts belong in Git. Raw datasets, checkpoints, embeddings, model outputs and logs live under ignored directories. Private email, project slides and the literature PDF archive are not part of this code repository. The literature archive remains in the sibling GSPA workspace at `retron-literature/`.

Project code is BSD-3-Clause. Source datasets and pretrained models retain their own licenses and attribution requirements; this repository's license does not relicense them.
