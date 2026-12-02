# RFD3NA protein sequence postprocessing audit

The released RFD3NA generator and the paper's protein-design pipeline are different comparison endpoints. Keep raw joint sequence/structure generation visible, and separately label a protein-redesign cascade. This audit and its fixed settings were chosen before main benchmark outcomes; staging does not execute the benchmark.

## Primary evidence

The [Science paper, DOI 10.1126/science.aeh2982](https://doi.org/10.1126/science.aeh2982), page 3, explains that protein sequence/structure consistency improved after ProteinMPNN redesign. Its protein-design tasks therefore used ProteinMPNN, or LigandMPNN when non-protein atoms were present, after diffusion. Generated RNA sequences were used directly for RNA-design challenges. This supports adding protein postprocessing, but does **not** establish a published retron-specific joint de novo recipe or verify its task-specific supplementary hyperparameters.

The local primary paper is `../gspa/retron-literature/joint-codesign/papers/rfd3na-science-2026.pdf`; its extracted text lines 153–162 contain the relevant paragraph. The [saved primary-source audit provenance](/mnt/data2/leechuck/gspa/retron-literature/joint-codesign/ligandmpnn-cascade-audit/audit_provenance.json) sits in the user-requested `/mnt/data2/leechuck/gspa/retron-literature/joint-codesign/` folder, alongside original source documents, license, source hashes and the paper hash/page reference.

At pinned Foundry revision `1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb`, `models/rfd3na/README.md` recommends checkpoint **1190** and `read_sequence_from_sequence_head=False`; checkpoint **890** is identified with article Figure 2. The MPNN advice in its nucleic-acid binder tutorial is inherited verbatim from the RFD3 tutorial (the two files differ only in two unindex-syntax lines). The paper independently supports that advice, so it should not be dismissed solely as copied documentation. Foundry's BSD-3-Clause license explicitly covers its source and referenced weights.

## Original implementation and fixed cascade

Foundry's `models/mpnn/README.md:4` explicitly advises benchmarking with the original MPNN repositories while its reimplementation is being validated. We therefore stage [original LigandMPNN](https://github.com/dauparas/LigandMPNN/tree/26ec57ac976ade5379920dbd43c7f97a91cf82de), revision `26ec57ac976ade5379920dbd43c7f97a91cf82de`, unchanged.

The [official default ligand checkpoint](https://files.ipd.uw.edu/pub/ligandmpnn/ligandmpnn_v_32_010_25.pt) is `ligandmpnn_v_32_010_25.pt`: 32 protein neighbors, 25 context atoms and 0.10 Å training backbone noise. Retrieved size is 10,541,943 bytes and SHA256 is `161cd264061fda9680cbb940255522ae42f2966c552d045d87913d9452a80970`. This digest pins retrieved bytes; no independently published upstream digest was identified. The original README explicitly licenses both code and model parameters under MIT.

The original `run.py` defaults to **ProteinMPNN**, so the cascade must explicitly choose `model_type=ligand_mpnn`. Its released defaults are temperature 0.1, batch size 1, one batch, atom context enabled, fixed-protein sidechain context disabled and sidechain packing disabled. The default seed is random; our prespecified override is seed **17**. These are released-code settings, not asserted supplementary settings from the Science experiments.

For each planned parent structure, retain exactly one protein redesign and preserve its generated RNA sequence, RNA atom coordinates and protein backbone. Select the actual protein chain from the audited chain mapping. Preserve all attempts, including conversion/parser failures; do not select sequences by model confidence, structural scores or retron compatibility. RNA is reused, not generated again. Additional compute and paired raw-versus-cascade outcomes must be reported separately.

The original parser treats RNA as non-protein atomic context. A conversion audit must establish that the intended RNA atoms remain present; restricting parsing to only the protein chain would remove the interaction context. Mutated protein sequences must not be paired with the original incompatible sidechain identities. Evaluate sequence-to-complex refolding with the same fixed RF3 budget; backbone consistency remains meaningful without claiming unchanged protein sidechains. Applying the same postprocessor to multiple generators is a separate control for postprocessing effects.

NA-MPNN is a distinct multipolymer inverse-folding model, not the protein postprocessor specified in the RFD3 paper. Allowing it to redesign RNA would change the fixed-RNA cascade question.

## Staging and verification

Original source lives at `outputs/tools/ligandmpnn-26ec57ac`; the checkpoint, MIT notice, retrieval manifest and 184-file source hash manifest live at `checkpoints/joint-codesign/ligandmpnn`. No upstream source is patched.

The first CPU-only compatibility attempt, ORIX job 433156 using `scripts/hpc/orix_ligandmpnn_prepare.sbatch`, failed before loading weights: the unchanged bundled OpenFold code requires `np.int`, removed in NumPy 1.24. The base Python 3.12/Boltz NumPy 1.26 environment is therefore unsuitable. Its separate overlay, installer metadata and failure log remain preserved; no alias monkeypatch or upstream edit was made.

`scripts/hpc/ibex_ligandmpnn_prepare.sbatch` instead reuses the existing IBEX `esmfold_hf` Python 3.10/Torch 2.5.1 environment read-only. A separate `outputs/envs/ligandmpnn-parser-py310-v1` overlay pins the original NumPy 1.23.5, ProDy 2.4.1, BioPython 1.79, SciPy 1.12.0 and parser requirements. Its pip cache is private to the CPU job. Torch 2.5.1 remains an explicit deviation from original Torch 2.2.1; this is a compatibility environment, **not** an exact original environment reproduction. Installer metadata retains package URLs and hashes, and a full resolved package list is saved. Runtime readiness requires the actual CPU gate to pass.

The initial IBEX import gate, job 56945977, exposed ProDy's dependency on `pkg_resources`, which modern setuptools no longer provides. Pinned setuptools 75.8.0 is therefore included in the isolated overlay. The next gate, 56946173, found `ml-collections` also requires `six`; a full dependency check identified this as the sole remaining unsatisfied requirement. The incremental `ibex_ligandmpnn_gate.sbatch` adds pinned six 1.16.0 to the already installed overlay, preserves both failed attempts and runs `pip check` before model imports. The complete preparation recipe includes these dependencies for fresh installations.

`scripts/audit_ligandmpnn_install.py` verifies the clean pinned source, every source-file hash, checkpoint size/hash, actual imported original module, strict CPU state-dict loading, architecture and finite weights. It saves resolved versions and explicitly records that no sequences were sampled and no benchmark was executed. This gate establishes availability and load compatibility; parser fixtures and the scientific wrapper remain separate validation requirements.
