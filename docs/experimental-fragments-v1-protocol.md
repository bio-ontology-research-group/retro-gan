# Supplementary experimental-fragment adaptation

Frozen preparation protocol, 3 December 2026. This is an independently labeled small-data study authorized alongside the primary catalog experiment, not its replacement. All five systems were already examined during development or structural-transfer assessment. Evaluation means withheld from the new adapter's optimization; it does not mean unseen by investigators or excluded from foundation pretraining.

The exact protocol is [experimental_fragments_v1.json](../configs/joint_codesign/experimental_fragments_v1.json), SHA256 `83ffd284541e4ae462e0cdeb3da661c597d400f91bfb1f3aff8413a8c81a5304`. The atom inventory is [experimental-fragments-v1-atom-inventory.json](../reports/joint-codesign/experimental-fragments-v1-atom-inventory.json). The ignored preparation manifest is `data/structure_reference/experimental_fragments_v1_45refolds/manifest.json`, SHA256 `76340909a3ec5a41bc44b31eb5e66167399449f85270ca87b8736cdafc5ea3aa`.

## Fixed groups and observed material

Ec83 remains training/development because it was the original exposed scaffold. Sort the remaining four case identifiers by SHA256 of `experimental-fragments-v1:17:CASE_ID`: first two train, next validation, last evaluation. No prior prediction score, profile result or new outcome enters this assignment. All structures in each original combined RT/RNA homology group retain the same supplementary assignment.

| System | Supplementary split | Protein / RNA length | Incomplete protein residues |
|---|---|---|---|
| Ec83, 9E8Z | Train | 306 aa / 38 nt | 15 |
| Eco7, 9KJX | Train | 308 aa / 41 nt | 0 |
| ATPase-associated I-A, 9N69 | Train | 308 aa / 41 nt | 32 |
| Kva2, 36HT | Validation | 327 aa / 37 nt | 0 |
| Eco8, 9P4J | Evaluation | 368 aa / 65 nt | 2 |

All five selected chains are contiguous in original residue numbering. The other two original representatives have internal unresolved intervals and are excluded from this supplementary preparation on that basis alone. No conformer, symmetry copy or residue is counted as an independent system.

The extraction retains **17,638 observed heavy atoms**, all required backbones, and all canonical RNA heavy atoms. It retains 49 protein residues with absent canonical side-chain atoms; no missing atom is filled. Optional terminal OXT/OP3 atoms are not demanded at every residue. Each selected original atom was checked against the already frozen observed-target record, and the new PDB was reparsed to require exact coordinate, atom identity, occupancy and temperature-factor preservation. Canonical renumbering has an explicit per-residue map; no internal gaps were concatenated.

RNA is the experimentally observed mature/product-associated fragment, not a verified full precursor. DNA and effectors are omitted from the binary input but retained in the source assembly and provenance. The observed binary pose does not establish autonomous two-partner binding.

## Native training eligibility — fixed gate definition

The experimental adapter must parse these actual PDBs without adding missing atoms, apply all-free sequence and coordinate conditions, and preserve chain lengths/identities. Complete-residue tokens may receive native supervision. For each incomplete canonical residue, the provisionally approved policy sets `is_resolved_mask=False`: its actual observed partial geometry remains context, but it receives no optimized coordinate/latent/sequence target. Expected supervised protein counts are 291, 308, 276, 327 and 366 respectively; RNA counts remain 38, 41, 41, 37 and 65. These counts require confirmation by the actual feature and frozen-autoencoder gates, including atom masks and loss masks.

Do not substitute zero coordinates for absent atoms or silently call incomplete latents fully resolved. A failed native gate stays a failure; it does not authorize atom completion or reassignment. The new evidence adapter validates experimental provenance independently. Original catalog `filter_pass`, train/validation labels and teacher confidence thresholds remain untouched.

## Training and matched evaluation

Proposed training reuses the released RFD4 model, frozen autoencoder and existing native joint objective: rank-8/alpha-16 LoRA, learning rate 1e-5, seed 17, physical batch one/effective batch four, at most 200 updates, fixed-noise validation every 25 updates, patience three. Selection uses only supplementary validation loss. The first 25 updates are a real checkpointed training/resource pilot, not an extra hyperparameter trial. Both-polymer gradients, parameter changes and exact official adapter reload must be demonstrated. Resource selection will follow actual CPU gates; no training job is authorized by this preparation report.

The prospective generation budget is **70 native calls and 80 paired assessment rows**. At all five exact fragment lengths, seeds 17 and 23 give one joint sample from each of pristine RFD4, supplementary adapted RFD4 and the released RFD3NA model with its separately declared approved compute implementation: 30 joint calls. Pristine/adapted RFD4 additionally produce independent protein and RNA draws at each case/paired seed: 40 monomer calls, forming 20 pairs. Swapping RNA between the two joint seeds within each model/case supplies 30 further pairing controls without new generation. Monomer seeds are fixed by the protocol's separate polymer hash domains. Unmeasured swaps are not negative binding labels.

RFD4 keeps 60 integration steps/180 network passes; RFD3NA keeps 200 native steps and `low_memory_mode=False`. Both sequences and coordinates are free. Reuse a prior baseline sample only if actual lengths, seed, mode, conditions and complete implementation/runtime identities match; no reuse is assumed. Retain every failure and every poor structure, with no quality-based redraw. The fixed independent RF3 endpoint has 45 rows: seed17 for all five cases × three joint models (15), × two independent-partner models (10), × three swapped joint models (15), plus the five observed native-fragment pairs. RF3 uses exact sequence-only inputs, no MSA/templates/coordinates, 50 steps, 10 recycles, one sample and prediction seed17. Missing source rows stay unavailable. Reuse requires identical two sequence hashes, settings, checkpoint and native input identity; the full deposited RNA is not the observed fragment. Intrinsic geometry/profile diagnostics retain all80 paired rows and40 monomer rows, with no fabricated joint pose for swaps or independent pairs.

Report native validation loss, decoded identities, structure integrity, known-template similarity/memorization, profile diagnostics and independent refolding with its calibration limitations. Fragment lengths limit interpretation of RT profile sensitivity. This study can show real joint-generator adaptation on a small exposed structural set; it cannot establish full-length RT activity, precursor recognition or fresh generalization.

## Initial preparation evidence

Five meaningful preparation regressions pass: split order invariance, missing-side-chain retention, changed-coordinate rejection, internal-gap rejection and lossy-serialization rejection. Frozen source and every prepared file hash are recorded. Earlier preparation drafts are preserved and explicitly superseded by the final manifest above. No native autoencoder gate, scientific training, generation or cluster job was executed in this preparation step.


## Completed native CPU gate

The separately approved ORIX CPU job completed in 61 seconds with all five actual frozen-autoencoder and modality-loss gates passing. All 22 retrieved artifacts were checksum-verified. Independent inspection of every saved tensor cache confirmed full fragment lengths, exact excluded-residue masks, observed-atom masks, all-free sequence/coordinate conditions and the fixed three/one/one assignment. Protein supervised counts are 291/308/276/327/366; every RNA token remains supervised. No missing atom was invented. The native pipeline explicitly removed Kva2's optional terminal OXT atom; the original observed input retains it and the removal is recorded. This yields 17,637 encoded atoms from 17,638 original observed atoms without changing residue supervision.

The prepared manifest is `outputs/experimental-rfd4-fragments-v1-prepared/manifest.json`, SHA256 `6aaa6145d515b11327e42d0e0b2d567b30e49f0a02ac45029359f392529ac7f1`. Scheduler peak memory was 3,761,884 KiB; the timed native command took 53.16 seconds. No denoiser, optimizer, GPU allocation or generation ran. See [native CPU result](../reports/joint-codesign/experimental-fragments-native-CPU-result-434825.json) and [independent parent review](../reports/joint-codesign/experimental-fragments-native-434825-parent-review.json). Training still requires its separately reviewed finite launch.
