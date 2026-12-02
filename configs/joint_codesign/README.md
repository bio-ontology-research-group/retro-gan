# Joint-model pilot input

Use `synthetic_40rna_80protein_v2` for the first native CPU/GPU smoke.
The earlier v1 records the rejected input-only specification; it was not run on a GPU.

The pinned Foundry parser requires an input structure when explicit selection flags
are present. Its own multipolymer examples use AMP.pdb as an unused parser fixture.
We retain that exact small public fixture and its upstream BSD-3-Clause license in
`upstream/`. The model input contains no ligand selector or retained source segment.
CPU preflight must prove exactly40 RNA plus80 protein residues, two chains, no
nonpolymer atoms, no motif flags, and only generated source components40R and80P.
Zero fixed-coordinate flags alone do not satisfy this audit.

Source: RosettaCommons/foundry commit1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb,
models/rfd3na/docs/input_pdbs/AMP.pdb.
SHA256:4b5328104654b306f1e48e18f2305760d07f5d8ee9b798107df0760b259d5c95.
