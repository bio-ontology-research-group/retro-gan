# Joint retron sequence–structure co-design: execution protocol

Status: design approved for feasibility work on 2 December 2026; no new model results yet. The completed RNA-only study remains in `reports/study-results.md` and is not a joint generator. This document defines the next study before its outputs are inspected.

## Objective and model

Generate both an RT amino-acid sequence and an RNA nucleotide sequence together with their three-dimensional complex. Both polymers must participate in one coupled generative process. Independent sequence generation followed by pairing or ranking does not satisfy this objective. Preserve natural pairing information from the existing catalog, but do not equate genomic association with measured binding.

Use the released RFdiffusion3NA model as the primary foundation: its joint atom diffusion represents protein and RNA identities through atom geometry and produces coordinates and sequences. Pin RosettaCommons/foundry commit `1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb`, verify the downloaded 1190 checkpoint, and use the officially recommended geometry sequence readout. Audit actual conditioning masks: both sequences and coordinates must be free except explicitly documented catalytic or structural constraints. Do not infer designability from output sequence changes alone.

Primary sources: [official model documentation](https://github.com/RosettaCommons/foundry/tree/1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb/models/rfd3na), [Science paper](https://doi.org/10.1126/science.aeh2982). Source snapshots and papers are retained in the sibling `gspa/retron-literature/joint-codesign` archive.

## Mandatory existing-model benchmarks

The user explicitly requires benchmarking against existing models. Every retron-adapted model must be compared with the unchanged released checkpoint on identical cases, conditioning information, sampling budget, and evaluation code. Preserve pristine checkpoints and baseline outputs before adaptation. A second independently released joint generator will be run if its weights, licensing, and supported inputs permit a meaningful comparison; inaccessible or incompatible methods must be documented rather than assigned fabricated results.

The second selected joint baseline is **RFD4-Proteina**, released in November 2026, with public BSD-3-Clause weights and a unified protein/nucleic-acid autoencoder. Pin source `db115afc6ebd9e00157e22151dda3dea94b8f183` and Hugging Face revision `5ec66c399bf0b48727ab24e6b298dcf33864fa07`. Its existing fine-tuning support also makes it a candidate for retron adaptation after a measured joint inference pilot. Selection is based on released capabilities and feasibility, not observed retron performance. Sources: [official code](https://github.com/RosettaCommons/RFD4-Proteina/tree/db115afc6ebd9e00157e22151dda3dea94b8f183), [released model](https://huggingface.co/nvidia/RFD4-Proteina/tree/5ec66c399bf0b48727ab24e6b298dcf33864fa07), [paper](https://doi.org/10.64898/2026.11.12.766037).

The required comparisons also include **RFD3NA → original LigandMPNN**, separately labeled as downstream protein redesign rather than another joint diffusion generator; see the [primary-source and fixed-settings audit](ligandmpnn-cascade-audit.md). Preserve all raw RFD3 outputs, then add 32 joint protein redesigns and eight independent protein-only redesigns: **40 additional CPU sampling calls**, with no quality selection or retries. Generated RNA is reused unchanged. Retain exact protein-backbone/RNA coordinates, remove incompatible original protein sidechains, and evaluate the resulting backbone-only protein scaffolds with the same fixed refolding budget. Missing or malformed parent attempts remain failures. Cross-method scaffold comparisons use the common protein CA and RNA C4′ anchors. Contact recovery against a backbone-only redesigned scaffold must not be pooled with recovery against all-atom source scaffolds; common predicted-complex interface metrics remain separately comparable.

Distinguish separate tasks: unconditional joint generation, structural-template-conditioned joint redesign, fixed-scaffold sequence design, and fixed-RT RNA generation. Models receiving a native complex are not directly comparable to models given only lengths or sequences. RNAtranslator is a fixed-protein sequence-only reference, not a joint competitor. Boltz2 is a structure predictor, not a generative baseline. When Boltz2 provides training pseudolabels, Boltz2 refolding measures teacher self-consistency; a separate predictor or experimental structural target is required for an independent endpoint. Include unmodified natural pairs, within-system partner swaps where possible, and independent-generation controls; swapped pairs are unmeasured associations rather than experimental nonbinders.

## Data and leakage

Freeze hashes and inclusion/exclusion decisions before model selection. Group structures by RT/RNA system and sequence similarity, not PDB identifier: multiple copies, conformers, assemblies, or effector states do not create independent biological examples. Record deposited and resolved sequences separately, residue mapping, missing internal segments, RNA/DNA chemistry, omitted DNA/effector context, and experimental versus predicted coordinates. Never concatenate unresolved internal gaps into apparently continuous training polymers.

Most retron complexes describe a processed msrRNA–msdDNA product. A protein plus processed RNA extracted from those structures is a useful explicitly scoped pilot, not a complete precursor-recognition structure. Catalog RNA regions are covariance-model matches, not verified complete precursors. A precursor study requires compatible sequence boundaries and separate predicted-structure provenance.

The previous catalog test set has already been evaluated and is now an exposed transfer diagnostic. Do not relabel it as untouched. Structural holdouts must exclude homologous systems from retron adaptation. Check foundation-model deposition cutoffs and homolog overlap separately; a newly released structure does not automatically establish absence from pretraining. Scaffold-conditioned reconstruction cannot establish de novo fold generalization.

## Execution and adaptation gates

1. CPU preparation: verify source, license, checkpoint hash, environment, mixed-polymer input parsing, and conditioning masks. Download/preprocess outside GPU allocations.
2. Short measured single-GPU pilot: first a small synthetic mixed polymer to validate actual execution, then an audited real retron scaffold. Preserve outputs, failure records, runtime, memory, and utilization. Synthetic success is not retron success.
3. Freeze a feasible benchmark panel and matched inference settings using development cases only. Run the unchanged foundation baseline before adaptation. Benchmark both complete generated sequences and coordinates, including failed cases.
4. Train/adapt on training systems only. Prefer a small, documented parameter update to the actual joint model over a separate posthoc ranking scheme. Determine whether full-complex or interface-crop training is feasible from measured memory. Crops must contain both polymers; record the difference between crop training and full-complex inference. Predicted training structures require confidence filtering fixed before evaluating held-out systems and must retain their provenance. Do not silently substitute a template-only workflow for retron training.
5. Evaluate held-out pairs and generated pairs with the same pipeline for baseline and adapted models. Preserve all checkpoints, splits, seeds, logs, and failures; report unsuccessful adaptation honestly.

## Evaluation contract

Report all attempted outputs as the denominator: valid polymer alphabets, complete sequences, sequence changes on both polymers, finite coordinates, expected lengths, internal breaks, bond geometry, severe clashes, and protein–RNA contacts. Interface contacts alone do not demonstrate binding. Report novelty with identity and aligned coverage for both polymers; quantify diversity and exact scaffold/training recovery.

Refold generated sequence pairs with an independent predictor using identical settings for all models. Compare protein and RNA geometry separately and jointly, including interface relative orientation, contact recovery, and confidence where the predictor supports it. Align the whole complex consistently rather than separately aligning away an incorrect interface. Compare against natural-pair and swapped-partner controls. Distinguish predicted self-consistency from experimental accuracy and annotate predictor-training overlap.

Evaluate retron-family RNA covariance-model compatibility and RT sequence/domain conservation as additional diagnostics. These are related to dataset selection, not independent proof of recognition. Preserve catalytic residue constraints and assess them explicitly; preserving a few residues does not prove reverse-transcriptase activity.

Select settings with development cases only. Report per-system results and the number of independent systems; bootstrap over systems only if support is adequate. Do not manufacture statistical certainty from many conformers or samples from a few scaffolds. Predeclare sample counts and thresholds in the frozen run manifest after the feasibility pilot, before generating benchmark outputs.

## Resources and completion

Use isolated environments and project-local scratch. ORIX long jobs require measured sustained utilization of at least 75% on every allocated GPU; use IBEX or other suitable resources when the real workload cannot meet that rule. No filler work or GPU-held CPU preprocessing. Use Slurm and preserve job receipts.

Completion requires runnable joint generation, actual retron adaptation or a documented attempted adaptation with its failure evidence, matched existing-model benchmark results, an independent parent audit, and reviewed code/results pushed under the user's standing authorization. Computational success must not be described as demonstrated binding, reverse transcription, or defense activity.

## Matched baseline dispatch

`scripts/dispatch_joint_benchmark.py` maps the two unchanged generators to 64 joint and 32 monomer draws, using the 46 verified native inputs. It preserves the full plan of 200 paired rows and 56 monomer components, including the adapted model and downstream controls that it does not itself execute. It calls the existing native attempt wrapper and retains invalid outputs and failures.

Before launch, build the final inventory on the execution host from the frozen protocol and source snapshot. The runtime policy must bind the actual full-size pilot outputs, effective sampling configuration, software versions and source hashes; a proposal or workstation draft is insufficient. The original largest-case seed-17 pilot is registered as its planned draw and reused without resampling. Each backend sets an exclusive project source path and verifies actual imports in its selected interpreter; RFD4 also checks the implementation hash recorded by inference. Seven focused tests passed in the initial parent review, including polluted inherited import paths and changed implementation rejection.

After RFD4's successful full-size run and RFD3's A100 memory failure, the common protocol freezes the original cases, seeds, counts and native sampling budgets with explicit resource gates for each backend. RFD4 may proceed using its completed pilot; RFD3 remains unavailable until its larger-memory run succeeds. The RFD3 initialized configuration is preserved as configuration evidence only. This amendment permits independent scheduling, not omission of the RFD3 comparison or adapted-model rows. Sixteen focused tests passed in parent review, including rejection of a pending or failed backend and preservation of every planned row. Final host inventory, runtime-policy binding and actual matched generation remain required.
