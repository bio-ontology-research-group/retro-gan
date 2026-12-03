# Supplementary fragment intrinsic assessment

Preparation retained all **80 paired rows, 40 monomer rows and five observed controls**. It found 26 valid paired rows and four valid monomers and independently parsed 12 generated joint structures, four monomers and five observed structures. The current pooled inputs contain 33 protein and 33 RNA queries. These counts describe an incomplete snapshot. Freeze the profile query pool again from the final ledger after recording the remaining generation outcomes.

## Metrics and scope

- **Sequence and reference similarity.** Record decoded lengths, hashes, distinct sequences and positional identity to equal-length observed templates. Use the existing MMseqs settings to report local matches against the three actual observed adaptation training fragments. The training reference pool excludes validation, evaluation and the larger catalog. Search hits and positional similarities describe these references.
- **Profiles.** Use the existing general RT HMM and 21 pinned RNA covariance models with their existing thresholds and pooled database policy. Report paired, monomer and observed-control rows separately. The legacy full-length field refers to the planned fragment lengths here. A strict CM hit does not establish precursor recovery, and a missing hit is inconclusive for these fragments.
- **Geometry and known-template similarity.** Apply the existing broad backbone and interface diagnostics to the verified native coordinates. Use the original observed atom masks for equal-length positional fits and assembly contact comparisons. Monomers have chain checks and observed-anchor fits where possible. Derived pairs have no joint generator pose. The optional US-align panel below compares each generated polymer against all five observed fragment templates, including different lengths.
- **Failures and refolding.** Keep every planned row with its availability and source status. The separate RF3 workflow uses the fixed 45-row ledger and the reviewed assessment script to distinguish observed-fragment accuracy from generated scaffold self-consistency. Intrinsic preparation consumes the companion workflow's index and leaves it intact.

## Commands and current inputs

Run from the project root. The first command prepares geometry, template diagnostics and checksum-bound FASTAs. The second is the existing one-shot CPU search and parse workflow. Reproduce the preparation check with the exact inputs below. For the final assessment, use the final reviewed index SHA256 and a fresh output directory.

```bash
export TMPDIR="$PWD/work/pytest-parent"
export PYTHONPATH="outputs/joint-diagnostic-deps:outputs/generator-deps:outputs/structure-deps:src"
INDEX=outputs/joint-rf3-supplementary45-cpu-increment-v1/paired_index.json
INDEX_SHA=f263b00255cea9a676142a76aad4539f8941e5f7fbc0f3d28a5a5eda7d5797a2
PLAN=outputs/experimental-generation-inventory-v1/generation_plan.json
PREPARED=outputs/experimental-rfd4-fragments-v1-prepared/manifest.json
ASSESSMENT=outputs/experimental-fragment-intrinsic-v1
.venv/bin/python -B scripts/prepare_supplementary_intrinsic.py \
    --index "$INDEX" --index-sha256 "$INDEX_SHA" --plan "$PLAN" \
    --prepared "$PREPARED" --output "$ASSESSMENT"
.venv/bin/python -B -m retro_gan.evaluation.joint_sequences \
    --stage run --output "$ASSESSMENT" \
    --cmsearch outputs/tools/infernal-1.1.5/cmsearch --mmseqs mmseqs --threads 8
```

The CPU-only preparation check is under `work/supplementary-intrinsic-v1-dry2`, with preparation SHA256 `3a5e3d37591c2942499a2a6f5bf4f0e55a90b005ed8933170b20a06855cecc51`. Infernal 1.1.5, pyhmmer 0.12.3, MMseqs2 and Biopython were found locally. Twenty-eight focused tests passed. No search, RF3 inference, or native generation ran. The Eco8 loss result had no role in the assessment configuration.

## Cross-length structural template comparisons

US-align 20261019 is built locally from the authors' source commit `23f14ffcf8647f2dc1c0e01043db3a7f3a661c28`, with the original license and notices retained under `outputs/tools/usalign-23f14ff`. The binary SHA256 is `712f140332145538c8d92f60b5801c47b57a5e2713ad4a915599114c8bc2092b`. The monomer alignment uses protein Cα and RNA C3′ anchors, following the tool's defaults. The PDB transport serializes existing coordinates to 0.001 Å. Missing anchors stay missing. Both TM-score normalizations and both aligned fractions use observed anchor counts, which are listed alongside full fragment lengths. [Pinned official source and license](https://github.com/pylelab/USalign/tree/23f14ffcf8647f2dc1c0e01043db3a7f3a661c28), [official US-align manual](https://zhanggroup.org/US-align/)

For the fixed 30 native joint attempts and 40 monomer attempts, there are 100 planned polymer structures and 500 comparison rows against the five templates. The partial ledger supplies 28 polymer structures and 140 available comparisons. Each template carries its original TRAIN, validation or evaluation label, and all five rows per polymer are retained, including unavailable structures and tool failures. No score cutoff or model-selection rule is applied. Per-polymer similarity does not assess interface resemblance, and a five-template panel cannot rule out pretraining memorization.

Two observed self-controls gave scores of 1.0 and zero RMSD. The observed Ec83-to-Eco8 unequal-length controls gave query- and template-normalized scores of 0.8071 and 0.6845 for protein and 0.2126 and 0.2005 for RNA. These four comparisons checked tool behavior and anchor counts. No generated-to-template comparison was run.

```bash
# Use the environment above. INTRINSIC is the fresh, reviewed intrinsic output.
INTRINSIC=work/supplementary-intrinsic-v1-dry2
INTRINSIC_SHA=3a5e3d37591c2942499a2a6f5bf4f0e55a90b005ed8933170b20a06855cecc51
ALIGNMENT=outputs/experimental-fragment-template-alignment-v1
.venv/bin/python -B scripts/assess_supplementary_templates.py prepare \
    --intrinsic "$INTRINSIC" --intrinsic-sha256 "$INTRINSIC_SHA" \
    --observed data/structure_reference/experimental_fragments_v1_45refolds/manifest.json \
    --output "$ALIGNMENT"
# Review the plan before the CPU alignment pass.
PLAN_SHA=$(sha256sum "$ALIGNMENT/alignment_plan.json" | cut -d' ' -f1)
.venv/bin/python -B scripts/assess_supplementary_templates.py run \
    --plan "$ALIGNMENT/alignment_plan.json" --plan-sha256 "$PLAN_SHA" \
    --output "${ALIGNMENT}-results"
```

The prepared partial-ledger alignment plan is `work/supplementary-usalign-v1-r2/alignment_plan.json`, SHA256 `aa79f25b451b993214dcee5ceddd339fa16b8e03d1227fc18f6704bc502b37a6`. Raw observed controls are in `work/supplementary-usalign-v1/observed-only-controls.json`.

## Refreshed snapshot after ORIX job 436367

The fresh index under `work/supplementary-intrinsic-436367` adds six verified adapted draws. It retains 22 valid native calls, four sampled terminal failures, four pre-simulation dispatch failures and 40 calls never started by the ORIX pool. Two of those 40 have approved IBEX pilot bindings. Approval alone does not establish dispatch or completion. The index has 32 valid paired rows and eight valid monomer rows. The previous snapshot is preserved.

Preparation retained all 125 intrinsic rows and 500 cross-length template rows. The current provisional pool has 41 sequences per polymer. The reviewed US-align local CPU run completed all 180 available comparisons in 23.45 seconds. The remaining 320 rows are unavailable. Per-template results and split summaries are preserved. No profile search ran because the final generation ledger is incomplete. [Cross-length result receipt](supplementary-intrinsic-436367-alignment-result.json)

Use the commands above with these prepared-snapshot bindings to reproduce the inputs. The run used the exact pinned US-align binary and official source listed above.

```text
paired_index.json  3095e0e2d1488e6be6ff61e96ba73ba9e00319e8e49962adf93957809d45b615
assessment/prepared.json  90af2e67e80c28405bc9e39a3cfb452ad78c31d1bc145d86fdb1f7fe355809cf
template-alignment/alignment_plan.json  46fbb9497e94fe4fdbd97713b2bee4217279100da771eb14d1d2825535c5cbff
reconcile.py  ce7118e5b54d169c05913e9caa266420e5c91ff4f3bcd61c77ae3ad053c56aef
scripts/prepare_supplementary_intrinsic.py  ba5635dd8748bda84402f4b83728bdb07e1ebf1e03a13f813049925fc984c1f5
scripts/assess_supplementary_templates.py  0e4d32403fe97e72c896e7270892537ca646541f0854ca9804bc15a5d42bed3f
```

The reconciler, intrinsic preparation, pooled diagnostic, geometry and generation checks passed 29 focused tests.
