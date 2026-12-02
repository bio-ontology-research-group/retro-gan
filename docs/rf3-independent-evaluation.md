# Independent sequence-to-complex evaluation with RF3

RF3 provides a prediction endpoint independent of the Boltz2 pseudo-label teacher. This does not imply its training data exclude the retron targets or their homologs. The pinned latest RF3 checkpoint is described upstream as trained through January 2024; structural transfer cases retain the separate exposure/cutoff annotations in the frozen panel.

The evaluator uses unchanged source at Foundry revision `1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb` and checkpoint SHA256 `364ef592fd8042a9cf4176d045015190f8322f961ccca38d891b20ca578d3bb0`. The checkpoint is BSD-3-Clause. Its upstream URL has no published checksum; the recorded SHA pins our downloaded bytes rather than an independently published digest. Tracked source modifications are rejected, and imported RF3 modules must resolve inside the pinned source tree.

## Fixed budget

`configs/joint_codesign/rf3_evaluation_v1.json` fixes one sample, seed 17, ten recycles and 50 diffusion steps for every generator, adaptation and native control. Early stopping is disabled, preserving poor predictions for assessment. Reference attention is selected explicitly; optional CUDA attention packages are not required. There is no best-of-many selection, MSA, structural template, product DNA or effector context in this binary evaluation.

The actual pinned configuration `models/rf3/configs/inference_engine/rf3.yaml:16` and constructor default use **50 steps**. The pinned `models/rf3/README.md:610` instead describes a **200-step** default while noting the 50-step option. We explicitly use the code/config value and retain this discrepancy in provenance. The evaluator does not silently inherit whichever default a later installation supplies.

## Input and execution gates

`scripts/run_rf3_evaluator.py --phase prepare` takes the canonical JSON-compatible Boltz sequence input (protein A, RNA B), emits native RF3 components and verifies the actual native parser preserves both complete sequences and residue positions. RNA is explicitly `POLYRIBONUCLEOTIDE`; it cannot be interpreted as DNA or protein. Template/conformer conditioning and MSA paths are rejected. The entire checkpoint is verified on CPU; later prediction checks the exact private-file size and modification timestamp against that receipt. A prepared input binds its source, settings, original and converted input hashes.

`--phase predict` invokes the native `RF3InferenceEngine` and saves its resolved configuration, all sample/confidence files, hashes, hardware and peak-memory/runtime information. A durable running receipt is written before model initialization. Existing attempts cannot silently rerun. A killed or failed attempt remains a failure rather than disappearing from the denominator. The native output layout includes `predictions/<case>/<case>_model.cif`.

`--phase assess` reports geometry and optional comparison to one of two distinct references:

- With `--reference-structure`, the reference must have the exact input sequences under an explicit chain/residue mapping. Results describe generated-scaffold refolding consistency, not experimental accuracy.
- With `--reference-observed-atoms`, supply `--native-panel` and `--native-case`. The panel must match the frozen transfer manifest SHA256 `b1636a9b8a39410edd0e3b049c2096952321753f5985b29e62c52466d63a5fdd`; both input bytes/full deposited sequences and observed-target hashes must match that case. Arbitrary same-length generated sequences cannot receive experimental-accuracy labeling.

Comparisons use a single complex-consistent rigid transformation, report mapped/reference anchor coverage and missing anchors, and exclude incomplete mappings from the primary accuracy endpoint. Ground-truth gaps are never filled with predicted coordinates. Protein/RNA contact recovery and RNA placement after protein-only alignment are reported separately. Binary experimental controls omit DNA/effector context; failures may reflect that omission and are not binding measurements.

## Reproduction

The CPU gate uses the existing isolated RF3-capable Foundry environment read-only:

```sh
PYTHONPATH=src python scripts/run_rf3_evaluator.py --phase prepare --source outputs/tools/foundry-1acc43ad --bundle checkpoints/joint-codesign/rf3 --input data/structure_reference/transfer_panel_v1/Ec83_development/native_binary.yaml --name Ec83_development --output outputs/joint-rf3-input-new
```

Use the same arguments with `--phase predict` only after the CPU gate and finite GPU pilot are reviewed. Native assessment adds `--reference-observed-atoms data/structure_reference/transfer_panel_v1/Ec83_development/observed_target_atoms.jsonl --native-panel data/structure_reference/transfer_panel_v1/manifest.json --native-case Ec83_development`. Keep each attempt in its own directory. Preparation does not load the model weights into a GPU or establish inference feasibility by itself.
