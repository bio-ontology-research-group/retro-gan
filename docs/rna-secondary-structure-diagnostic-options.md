# RNA coordinate-derived diagnostics: implementation recommendation

The initial proposal and pre-execution smoke plan below are retained as history. The completed native smoke and subsequent uniform-batch proposal are recorded at the end.

This is a read-only investigation and a proposed **posthoc descriptive diagnostic**, not a new acceptance threshold, training target or model-selection rule. No structural analysis, new prediction or installation was executed.

## Available implementation

Use the already installed **Biotite 1.6.0**, BSD-3-Clause, in the pinned RFD3/RF3 environment. Existing RFD3 and RFD4 environment receipts record that version. A direct read of the installed `biotite/structure/basepairs.py` produced SHA256 `5f984be24b219c76cae05a863c18671657e345eede0eae1ec3d4e16b43de0075`, exactly matching the public [v1.6.0 release source](https://github.com/biotite-dev/biotite/blob/v1.6.0/src/biotite/structure/basepairs.py). Both functions are exported by `biotite.structure`. The installed source, package metadata and remote hashes are retained under `outputs/tools/biotite-1.6.0-audit/`; this was source verification, not a new import or computational smoke test.

`base_pairs(array, min_atoms_per_base=3, unique=False)` returns residue-start atom indices and permits multiple pairing partners. The default `unique=True` selects among competing partners, so retaining all candidates is preferable for a descriptive graph. Without hydrogens, the documented method uses N/O proximity rather than confirmed hydrogen bonds. Its geometric criteria include base-origin distance, plane separation, normal orientation and exclusion of stacking. These calls should be named *geometrically plausible base pairs*, not verified hydrogen bonds. See the [official API](https://www.biotite-python.org/latest/apidoc/biotite.structure.base_pairs.html).

`base_stacking(array, min_atoms_per_base=3)` reports candidate stacked residue pairs using ring-center distance and orientation; its documented cutoffs are 4.5 Å, 23° and 40°. The implementation first searches C1′ neighbors within 15 Å, so stacking eligibility requires observed C1′ atoms as well as the base. See the [official API](https://www.biotite-python.org/latest/apidoc/biotite.structure.base_stacking.html).

## Important implementation limits

The installed code fits standard-base reference frames to observed atoms; its default permits only three matching base atoms. Canonical residue names bypass the modified-base mapping RMSD test. Its hydrogen-free pairing candidates include nonphosphate nucleoside N/O atoms, so these are not chemically complete donor/acceptor assignments. The stacking loop can dereference an unassigned frame after an incomplete base fails matching. We should preserve these source facts and avoid silently repairing the library or filling absent atoms.

For the primary descriptive table, propose eligibility only for canonical A/C/G/U residues with all expected base heavy atoms present, finite coordinates, unique atom names and accepted occupancy/alternate-location records. Require C1′ additionally for stacking. Report incomplete, modified and unrecognized residues explicitly as unassessable, including their missing atom lists; do not count them as unpaired. This is an assessment-coverage rule, not a quality gate for retaining generated samples. Preserve the existing broad bond/clash diagnostics alongside these results; fitting a base frame does not establish chemically valid RNA.

## Minimal integration after approval

Add a separate optional analysis function consuming the existing `read_atoms` result and explicit RNA-chain/residue mapping. Keep original coordinates and residue positions, missing intervals, observed sequence lengths and library warnings. Create an `AtomArray` only from observed eligible RNA atoms; translate each returned atom index back to the original residue key immediately. Do not concatenate gaps into an apparently continuous strand. Observed pairing across a missing interval may be reported with its true endpoints; a stem or sequence-continuity claim must not bridge an unobserved interval.

Return a raw pairing edge list, stacking edge list, observed/eligible/unassessable residue counts and paired/stacked fractions with explicit denominators. Optional AU/GC/GU labels describe residue identities only, not Leontis–Westhof interaction classes. Avoid a single forced dot-bracket string initially: multiple partners, gaps and tertiary interactions make the graph the safer primary artifact. No hydrogen addition, coordinate relaxation, ViennaRNA folding or secondary-structure completion is proposed.

Apply identical code to every available raw-generator, adapted-generator and LigandMPNN scaffold, plus RF3 refolds and the seven experimental controls. LigandMPNN preserves RNA, so cache identical RNA-coordinate hashes while retaining every planned row. Preserve missing and malformed outputs as unavailable rather than zero-edge structures. For generated-versus-refolded structures, compare residue-keyed pair/stack sets only on exact-sequence, jointly assessable positions and call this *self-consistency*. For experimental controls, use the existing observed-residue mapping and report reference coverage; comparisons concern the observed RNA conformation, not binding/activity. Do not convert all-atom or omitted-DNA context differences into an unseen-structure claim.

A small CPU-only smoke test on one observed experimental RNA and one generated RNA would be the next implementation check, followed by uniform batch assessment. The native environment is available; no new dependency or GPU should be needed. Any thresholds above belong to the unchanged library or explicit assessability policy, and must be recorded prospectively before this new diagnostic is computed. Existing model rankings, quality filters and failed outputs remain unchanged.

## Approved implementation, smoke awaiting review

The separate `retro_gan.evaluation.rna_geometry` module implements this policy without changing any frozen prediction, teacher or assessment worker. It verifies the exact installed Biotite version and reviewed source checksum before analysis, uses the existing `joint_structure.read_atoms` occupancy/alternate-location policy, and requires an explicit RNA chain and optional residue-number offset. Reports retain original and mapped residue positions, internal gaps, unsupported chemistry, missing base atoms, separate pairing/stacking coverage, raw residue-keyed edges and library warnings. Terminal missingness remains unknown without external sequence mapping. Library failures are unavailable graph results, not zero-edge observations. Native coordinate conversion, if any, is measured and recorded; no coordinates are completed.

Five focused tests cover noncontiguous numbering, multiple pairing partners, incomplete and modified residues, C1′-specific stacking eligibility, discarded-only residues, invalid returned indices, library failure retention and dependency identity rejection. These use a small backend test double to check orchestration; they do not establish native Biotite execution.

`configs/joint_codesign/rna_geometry_smoke_v1.json` binds two existing inputs: the development 9E8Z scaffold's 38-nucleotide RNA and the original full-length RFD4 sample's 129-nucleotide RNA. Both use chain B with residue offset zero, verified from their original mappings. Proposed resources are two CPU cores, 4 GiB RAM and ten minutes in the existing pinned native environment; no installation or job has been performed. After hash verification and creation of a new output directory, each invocation is:

```sh
"$RFD3_PYTHON" -m retro_gan.evaluation.rna_geometry \
  --structure "$STRUCTURE" --rna-chain B --rna-residue-offset 0 \
  --output "$NEW_REPORT"
```

The smoke checks execution and explicit coverage, with no minimum pair/stack count and no new quality or selection threshold. Uniform all-method reporting and any reference-versus-refolded graph comparisons remain later work.

## Completed native CPU smoke

The approved two-input smoke completed once on IBEX (56964870), with both pairing and stacking calls assessed and no library warnings. All 38 observed development-RNA residues and all 129 generated-RNA residues met the explicit eligibility policy. The observed RNA had seven plausible pairing edges and 11 stacking edges; the generated RNA had 59 and 95. These unequal-length, differently scoped molecules are not a quality ranking, and the graph counts do not establish retron identity, hydrogen bonds, binding or function. The generated RNA's existing backbone-outlier findings remain unchanged.

Seven raw artifact hashes, both original atom inventories, all edge endpoints, coverage and fractions were independently checked. Biotite's float32 coordinate conversion was recorded (maximum absolute differences approximately 0.00000757 Å and 0.00000189 Å). The CPU job took five seconds, with scheduler peak memory 557,876 KiB. No graph computation was repeated during the audit. See [the verified smoke receipt](../reports/joint-codesign/rna-geometry-smoke-56964870-review.json). The successful `rna_geometry.py` implementation remains byte-frozen.

## Uniform batch proposal (historical, before execution)

The separate `scripts/run_rna_geometry_batch.py` uses the existing deterministic index and explicit portable-record mapping to prepare a new RNA-only snapshot, leaving queued RF3 inputs untouched. It retains all 200 paired design rows, all 104 fixed RF3 rows, and seven observed experimental plus seven predicted experimental-control rows: 318 rows in total. A sequence-valid pair is not necessarily a joint structure. Native genomic sequences, partner swaps and independently assembled pairs acquire no fabricated coordinates; their separately recorded RF3 predictions are assessed only when actually available.

The prepared inputs include the four newly retrieved second-batch RFD4 structures. Of the 200 source rows, 11 currently have actual joint structures: nine unchanged RFD4 draws, one unchanged RFD3 draw and its one downstream protein redesign. Fourteen additional structures are the seven observed experimental controls and their seven already-completed RF3 predictions. The 104 fixed benchmark refolds are not yet locally available at preparation; they remain unavailable in this immutable snapshot. Newly completed predictions require a later snapshot, not silent changes to this one.

Experimental intrinsic graphs use their explicit original RNA chain and deposited-position numbering. A pre-computation check requires the selected original atoms to equal the curated observed reference exactly; this check passed for all seven references without calling either graph routine. Missing intervals and deposited-versus-observed lengths remain explicit. No cross-structure edge comparison or orientation correspondence is inferred.

The runner reuses an existing smoke report only when the entire structure hash, explicit chain/offset, successful graph states, reader, implementation and library identity match exactly. Repeated identical structure/mapping inputs can share the same verified result while retaining every row. It does not treat matching RNA sequence alone as coordinate identity, and it does not currently cache different full structures merely because their RNA coordinates happen to match. Source failures, malformed structures, unassessable graph calls and absent outputs retain distinct statuses and null results rather than zero-edge scores.

Proposed execution uses the existing pinned native environment, two CPU cores, 4 GiB RAM and ten minutes, without any installation or GPU. The manifest is prepared by `prepare --config configs/joint_codesign/rna_geometry_batch_v1.json --output NEW_DIRECTORY`; after parent review and immutable source/input staging, `run --manifest PREPARED/manifest.json --output NEW_RESULTS` performs only intrinsic graph assessment. No batch job has been submitted, no scientific threshold changed, and no model or prediction worker was modified.

## Completed uniform availability snapshot

The approved CPU batch completed once on IBEX (56966233) in 19 seconds, retaining all 318 rows. Both native pairing and stacking routines completed for the 25 available structures: 11 generated source structures, seven observed experimental RNAs and seven experimental-control RF3 predictions. One exact source/mapping/implementation-bound smoke result was reused; the other 24 structures received new native graph calls. All 25 reports have assessed pairing and stacking states, with no library warnings. The remaining 293 rows retain unavailable results: 189 source rows without joint coordinates and all 104 fixed benchmark refolds unavailable in the frozen preparation snapshot. Missing structures are not zero-edge results or failed geometry tests.

The raw results, execution receipt and resource log were retrieved with 31 verified file hashes. The report audit checked all 318 row identities and source metadata, reparsed the available original atoms, and verified residue inventories, eligible sets, edge endpoints and fractions without repeating native graph computation. Peak scheduler memory was 617,100 KiB with two CPU cores and no GPU. See [the batch results and audit](../reports/joint-codesign/rna-geometry-batch-56966233-review.json).

This remains an intrinsic-geometry availability snapshot, not a completed matched benchmark or a ranking across unequal-length, differently observed RNAs. Experimental observed fragments and deposited-sequence refolds retain their distinct coverage. No graph correspondence was inferred across structures, no new quality gate or model-selection threshold was introduced, and no prediction, generator or teacher worker changed.
