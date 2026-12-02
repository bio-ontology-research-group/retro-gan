# Compute options for joint retron RT–RNA design

Checked 2 December 2026. The initial inventory was read-only; the approved
RFD3NA environment/checkpoint staging is now in progress in a new project-local
CPU environment. Earlier study outputs and shared environments remain intact.

The primary joint sequence–structure model is **RFD3NA**, using the complete
pristine Foundry checkout at `1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb`.
It jointly generates protein and RNA atom coordinates and sequence identities.
The existing **ORIX Boltz-2** installation is a structure evaluator, not a joint
generative benchmark. A pristine unchanged RFD3NA baseline must precede adaptation.
RFD4-Proteina is being investigated as a separately pretrained joint comparator.

## Approved RFD3NA isolated staging

- Source: `outputs/tools/foundry-1acc43ad`; source and referenced weights are
  BSD-3-Clause licensed, verified in pinned `LICENSE.md`.
- Runtime: ORIX `outputs/envs/rfd3na`, Pixi, Python 3.12, Torch 2.11.0+cu128,
  AtomWorks 3.0.2, editable `rc-foundry[rfd3na]`. Only this extra is installed;
  RF3 CUDA extras are not requested. The CUDA12.8 wheel avoids selecting a newer
  Torch release requiring CUDA13.2. Setuptools is constrained below82 to satisfy
  the reviewed Torch requirement. The solved lockfile will be retained.
- Manifest: `configs/environments/rfd3na-pixi.toml`; CPU stage
  `scripts/hpc/orix_rfd3na_prepare.sbatch`:8CPUs,32GiB,1hour, `cpu-only`,
  account `pi-hohndor` (accepted by Slurm despite partition display routing).
- Checkpoint: official `rfd3na-1190.ckpt`,2,690,139,762bytes, staged at
  `checkpoints/joint-codesign/rfd3na`; new download uses exclusive partial-file
  creation, verifies byte count, computes SHA256 and preserves a read-only
  pristine checkpoint plus license/provenance. No independent upstream digest
  was available; the manifest records our downloaded-byte digest.
- All temporary/cache paths are project-local, including both `TMPDIR` and
  `LOCAL_DRIVE_MOUNT`. No model download/unpacking occurs in a GPU allocation.
- CPU job432627 failed during dependency solve because Conda setuptools84.2.1
  contradicted Torch's `<82` requirement; no shared files were changed. Corrected
  job432628 completed: imports/configuration pass; checkpoint SHA256
  `e8802fbc008cb4cf5a9a04985a331fb068288bdd9a5fcc6deb0861b09699039a`.
  Native CPU input432663 exposed the parser requirement for an input fixture;
  v2 uses a whitelisted upstream fixture with explicit exclusion checks.
  Input432676 built atoms but audit expected `80` instead of native `80P`.
  Diagnostic432681 proved no fixture atoms; corrected input432701 passed:
  80protein residues,40RNA residues,880atoms,no fixed sequence/coordinates.
  IBEX CPU job56938675 is installing both identical locked environments before
  the approved one-sample generic A100 pilot; no ORIX GPU duplicate is queued.
- Initial actual inference plan: one synthetic40ntRNA/80aa protein complex,
  both entire chains unfixed, one sample/native100steps, atom23 sequence decoding,
  at most30minutes on one H200. This establishes feasibility only, not retron
  function. Long ORIX work requires measured GPU utilisation of at least75%.

## RFD4 comparator staging and second-predictor availability

RFD4-Proteina source is pinned to
`db115afc6ebd9e00157e22151dda3dea94b8f183`; Hugging Face release is
`nvidia/RFD4-Proteina@5ec66c399bf0b48727ab24e6b298dcf33864fa07`.
CPU job432666 completed installation/import and selective download. Separate
Pixi environment uses Python3.12, Torch2.11.0+cu128, AtomWorks3.0.4,
PEFT0.21.3, Biotite1.6.0, editable package0.0.3 with `all-cuda12` kernels.
Only `model.safetensors`, `config.json`, `release-checkpoints.json`, and `LICENSE`
were downloaded; no containers or refolding assets. The1,742,660,596-byte model
matched official SHA256
`5b549dd61adb2f6c6b5cb95bda13f40f5e31556b4e6c755edc0ca6f011c68fb0`.
The source, pristine checkpoint, environment receipt and solved Pixi lock are
retained separately from RFD3NA. Embedded autoencoder/input validation remains
necessary before inference. Both model releases retain BSD-3-Clause licenses.

Chai1's official source identifies six model components, a traced ESM2-3B model
and conformer cache. Both HEAD and bounded GET to the official asset endpoint
returned HTTP403 from this workstation; no weights were downloaded and total
selective storage remains unverified. This is an access finding, not a statement
that the model is unavailable everywhere.

RF3 is a viable alternative predictor to investigate separately: the same pinned
Foundry source explicitly supports proteins/nucleic acids and RNA polymers.
Its registered latest remapped checkpoint URL returned HTTP200 with
3,038,876,446bytes. Source/license cover referenced pretrained weights under
BSD3; the registered model reports training data through January2024. No RF3
additional weights were initially downloaded; approved CPU job432709 subsequently
completed RF3 import and selective checkpoint staging, SHA256
`364ef592fd8042a9cf4176d045015190f8322f961ccca38d891b20ca578d3bb0`.
Its source provides native attention fallbacks
alongside optional CUDA12 cuEquivariance kernels. It is a distinct predictor from
the Boltz teacher, but neither predictor alone establishes experimental binding.

ORIX current ordinary scheduler forecasts for the30-minute H200pilot were
2days on `batch-h200` and about15hours on `freecycle-h200`; PI GPUs are occupied.
No duplicate GPU job was queued. IBEX previously measured A10080GB driver570.86.15
and glibc2.34, compatible with the pinned CUDA12.8/manylinux2.28 runtime; a separate
project environment is required there. GPU availability and input validation,
not extra model downloads, determine the next launch.

## Existing software and checkpoints

### ORIX

`/mnt/data/u/hohndor/boltz/venv` contains **Boltz 2.2.1**, Python **3.12.3**,
Torch **2.5.1+cu124** and PyTorch Lightning **2.5.0**. Versions were read from
package metadata and `pyvenv.cfg`, without importing Torch on the login node.
The installed license is MIT. The cache at `/mnt/data/u/hohndor/boltz/cache` contains:

- `boltz2_conf.ckpt`: **2,286,561,469 bytes**.
- `boltz2_aff.ckpt`: **2,062,139,170 bytes**.
- `mols.tar`: **1,855,662,080 bytes**, with an existing unpacked `mols/` directory.

There is direct evidence of successful previous inference: the saved
`boltz/logs/eq_flagship_complex-153063.out` records an H100 with **81,559 MiB**
reported memory, 15 protein-complex/monomer outputs and successful completion.
The corresponding script used one GPU, 16 CPUs, 128 GiB host memory and
`--no_kernels`. Its historical eight-hour request is not a measured requirement.
Those were single-sequence protein inputs; they do **not** validate an RT–RNA run.
The installed parser accepts RNA polymers. Existing weights were inspected by
filename, size and prior execution evidence, not rehashed in this inventory.

Boltz supports protein and RNA chains in one structure prediction, but its affinity
head is explicitly for small-molecule ligands binding protein targets. It cannot
be interpreted as an RT–ncRNA binding-affinity predictor. Its code and weights
are MIT licensed. Use local, precomputed MSAs or explicitly labelled single-sequence
inputs; no external MSA-service submission occurred here.
[Boltz repository](https://github.com/jwohlwend/boltz),
[input and affinity documentation](https://github.com/jwohlwend/boltz/blob/main/docs/prediction.md).

Other reusable installations:

- `/home/hohndor/pixi-envs/esmfold/.pixi/envs/default`: Torch **2.3.1+cu121**,
  Transformers **4.49.0**, Python 3.10 environment. ESMFold-v1 weights are readable
  under `/mnt/data/u/hohndor/folding/hf/hub/models--facebook--esmfold_v1`, snapshot
  `75a3841ee059df2bf4d56688166c8fb459ddd97a`; model file is approximately **7.9 GiB**.
  A second cache exists under `/mnt/data/u/hohndor/cache/huggingface/hub`.
- `/home/hohndor/pixi-envs/colabfold/.pixi/envs/default`: ColabFold **1.5.5**,
  JAX/JAXlib **0.4.31**, CUDA-12 JAXlib, Python **3.10.20**. This is an AF2-based
  protein-folding environment, not an AF3 protein–RNA installation.
- Existing retro-gan checkpoints include ESM2-150M, RNA-FM and RNAtranslator.
  Their prior manifests and study receipts remain the provenance authority.

No Chai, Protenix, AF3, ESM3, DPLM-2, ESM-IF1 or ProteinMPNN cache was found in
the scoped directories checked. This is not an exhaustive absence claim across
all users' storage.

### IBEX

`/ibex/scratch/projects/c2014/rob/miniconda3/envs/esmfold_hf` supplies Python
**3.10.20**, Torch **2.5.1+cu121** and Transformers **4.46.3**. The earlier retro-gan
GPU jobs successfully used this environment with a separate, pinned project
overlay; the shared environment was never modified. A second `esmfold` environment
has Torch **2.2.2** and Transformers **4.40.2**. These are protein-only folding
options, not ready-made complex co-design environments.

The readable ESMFold-v1 cache is
`/ibex/scratch/projects/c2014/rob/hf_cache/hub/models--facebook--esmfold_v1`, same
snapshot as ORIX, with a roughly 7.9 GiB model file. The shared home Torch cache
contains ESM1b-650M and ESM2-650M weights, but no observed ESM-IF1 checkpoint.
`rob/miniconda3/envs/colabfold-env` has ColabFold **1.5.5**, AlphaFold-ColabFold
**2.3.6** and JAX/JAXlib **0.6.2**; compatibility was not tested. An Infernal
**1.1.5** module directory exists at `/ibex/sw/rl9c/infernal/1.1.5`.

Project-local installation and output root:
`/ibex/scratch/projects/c2014/retro-gan`. The project filesystem showed about
**21 TiB free**; this is a transient shared-filesystem measurement, not an allocation.

### Workstation and Shaheen

The workstation has **56 logical CPUs**, **125 GiB reported RAM**, and approximately
97 GiB available at inspection. The retro-gan analysis `.venv` contains no Torch,
ViennaRNA, Boltz, Chai or Protenix package. Do not add incompatible model dependencies
to this completed-study environment. Existing local checkpoints include ESM2-150M
(about 566 MiB) and RNA-FM (about 1.2 GiB).

`outputs/tools/infernal-1.1.5/cmsearch` runs locally and reports **Infernal 1.1.5**.
Its previously verified SHA-256 is
`8cc3a5719093ca8cc97a5f359a184c288fbdee3f01d0f383dcf17abf48081a99`.
All 21 pinned retron RNA CMs are at `data/reference/rna_models`; retain their
existing source manifest. RNAfold/RNAcofold were not found on the workstation
PATH, in its analysis environment or the specifically checked cluster environments.

Shaheen retains `/project/k10018/sw/sqsh/rakpr.sqsh`, the source image for the
validated Infernal executable, and the existing retron code/data under
`/scratch/project/k10018/retro-gan`. No relevant neural complex-model environment
was identified in the project software catalog. Some `ppn` nodes advertise GPUs,
but Slurm's generic GPU type does not establish their model or device memory;
they are not a verified alternative for this workload.

## Models that would require a new environment or cache

| Model | Role | Current terms/access | Local state |
|---|---|---|---|
| Boltz-2 | Protein–RNA complex prediction | MIT code and weights | Cached, prior protein inference |
| Chai-1 | Independent complex predictor | Apache-2.0 code and weights | Not found |
| Protenix | Complex predictor; RNA-MSA variants | Version-specific conflict, below | Not found |
| AlphaFold 3 | Complex prediction | Separate weight/output terms | No legitimate local cache found |
| ESM3 open | Protein sequence/structure generation | Current Biohub model is MIT, ungated | Not found |
| DPLM-2 | Protein sequence/structure co-generation | Apache-2.0, ungated | Not found |
| ESM-IF1 / ProteinMPNN | Fixed-backbone protein sequence design | MIT repositories | Not found |
| ESMFold2 | Newer protein structure/design component | MIT, ungated | Not found |
| BoltzGen | Protein binder-design pipeline | MIT repository | Not found |

**Chai-1:** official installation example pins `chai_lab==0.6.1`; Linux, Python
3.10+ and a BF16-capable CUDA GPU are required. Its maintainers recommend A100/H100
80 GB or L40S 48 GB, with smaller devices usable for smaller complexes. The default
path predicts five structures; local MSAs/templates are optional. Stage model
downloads before a GPU allocation and set `CHAI_DOWNLOADS_DIR` to a project cache.
[Official Chai documentation](https://github.com/chaidiscovery/chai-lab).

**Protenix:** the current repository contains Protenix-v2, v1 and earlier
base/mini/tiny variants; newer variants support RNA MSAs. Its README's general
Apache-2.0 statement conflicts with an explicit April 2026 statement that **v2
weights are proprietary and cannot be redistributed without written consent**.
Do not treat v2 as unrestricted because the source code is Apache licensed. A
specific earlier checkpoint and its terms must be recorded before choosing it.
No weights were acquired here.
[Repository and licensing statements](https://github.com/bytedance/Protenix),
[supported models](https://github.com/bytedance/Protenix/blob/main/docs/supported_models.md).

**AlphaFold 3:** the current official repository supplies a direct Google weight
download link, so older descriptions of a mandatory request form are stale.
The weight terms still limit use to qualifying non-commercial work, restrict
redistribution, and restrict training similar structure-prediction models on AF3
outputs. It is therefore not the default source of unrestricted co-design training
labels. No access, acceptance, download or authorized local installation was
assumed. Its CPU data pipeline and GPU inference must be separate.
[Official access](https://github.com/google-deepmind/alphafold3),
[weight terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md).

**ESM3:** the current official Biohub repository and model card say MIT; do not
carry forward obsolete EvolutionaryScale non-commercial-license summaries without
checking the chosen revision. Public Hugging Face metadata reports `gated=false`
for `biohub/esm3-sm-open-v1`, revision
`47f0545b2b6daf26a93439a3cd610f4f7f3d5478`. The API license field is absent, while
the model-card license section explicitly points to MIT. This is a protein model,
not an RNA co-generator.
[Official ESM3 model card](https://huggingface.co/biohub/esm3-sm-open-v1),
[current ESM repository](https://github.com/Biohub/esm).

**DPLM-2:** a direct protein sequence–structure component with public 150M/650M/3B
checkpoints and a separate structure tokenizer. The official code repository is
archived, so pin source and dependencies rather than assuming a maintained latest
environment. Public metadata confirms Apache-2.0 and ungated access for:

- `airkingbd/dplm2_150m`: `3451d984d06497f835ed49634bd68c9dfb54d730`.
- `airkingbd/dplm2_650m`: `0bc69b644976c6680ab7e26669854d1979e8876e`.
- `airkingbd/struct_tokenizer`: `dd9b86fff06889d74ad00d45377a58a17df2d2c2`.

The upstream recipe uses a separate Python 3.9 environment. A 150M pilot is the
smaller integration option; single-GPU suitability and exact memory remain to be
measured. None of these checkpoints models RNA directly.
[DPLM repository](https://github.com/bytedance/dplm),
[650M model card](https://huggingface.co/airkingbd/dplm2_650m).

**ESM-IF1 and ProteinMPNN:** useful fixed-protein-backbone sequence-design baselines.
They do not provide joint RNA sequence generation. ProteinMPNN supplies its small
checkpoint files in the official repository; ESM-IF1 adds geometric dependencies
that should stay isolated from the completed-study environment.
[ESM archive/license](https://github.com/Biohub/esm-archive),
[ProteinMPNN](https://github.com/dauparas/ProteinMPNN).

**Newer optional stack:** the Biohub ESMFold2 model card is MIT and public metadata
reports ungated revision `69869f737beffec5294845ede23db5fc0b4f509e`.
BoltzGen is a protein-design pipeline, not a verified joint RT–RNA generator;
its current default adds ESMFold2, approximately 33 GB of additional weights/runtime
and a CUDA-13-compatible driver requirement. It is not interchangeable with the
cached Boltz-2 package. No official downloadable Boltz-3 checkpoint was verified
in this inventory.
[ESMFold2](https://huggingface.co/biohub/ESMFold2),
[BoltzGen](https://github.com/HannesStark/boltzgen).

**RNA structure tools:** Infernal is already available for family-consistency and
structure-aware alignment. ViennaRNA provides secondary-structure energies,
partition functions and base-pair probabilities; a new pinned installation is
needed. Its own package license permits research/educational/commercial use with
credit and redistribution conditions; do not relabel it MIT or GPL without checking
the distributed components. RNA-only folding energies do not establish RT binding.
[ViennaRNA](https://github.com/ViennaRNA/ViennaRNA),
[package license](https://github.com/ViennaRNA/ViennaRNA/blob/master/COPYING),
[Infernal](https://github.com/EddyRivasLab/infernal).

## Resource and installation plan

1. Reuse ORIX's existing Boltz executable and cache read-only for a small,
   explicitly reviewed native-versus-mismatched RT–RNA structure pilot. Write new
   inputs/results under `/mnt/data/u/hohndor/retro-gan/outputs/joint-codesign/` and
   never use `--override` against prior study directories. A proposed short pilot
   starts with one H200, 8–16 CPUs and 64 GiB host RAM, measuring actual device and
   host memory; this is a planning budget, not a measured requirement.
2. Create separate Pixi/Conda environments under the retro-gan project for
   DPLM-2 or current ESM3, and for ViennaRNA. Suggested roots are
   `retro-gan/envs/joint-dplm2`, `retro-gan/envs/joint-esm3`, and
   `retro-gan/envs/rna-structure`; checkpoints belong under
   `retro-gan/checkpoints/joint-codesign/`. No shared environment upgrades.
3. If ORIX utilization cannot remain at least 75%, use an IBEX A100 allocation.
   The earlier study verified an 80 GB A100 on `gpu109-09-l`; general Slurm A100
   labels do not distinguish 40/80 GB. Submit through the normal `batch` route
   with `--gres=gpu:a100:1`; IBEX automatically routes GPU partitions. ORIX currently
   offers H100 80 GB and H200 nodes, but our PI GPU allocation was occupied by
   unrelated work at inspection. No jobs were altered.
4. Perform downloads, unpacking, MSAs, covariance-model searches and CPU-only
   preparation outside GPU allocations. ORIX's 75% utilization rule requires a
   short measured pilot before a longer job, measuring every allocated GPU.
   Use no artificial work to satisfy utilization. The workstation is suitable
   for bounded CPU RNA checks; IBEX/Shaheen CPU work belongs in Slurm.
5. Use Shaheen primarily for large CPU preprocessing. Its observed same-user
   epilog cleanup can kill concurrent jobs on shared nodes; any new computation
   here must use a reviewed **exclusive-node** allocation. Read-only software
   remains under `/project`; writes belong under `/scratch`. Do not treat the
   untyped PPN GPUs as a verified neural-model resource.

Before a model pilot, preserve exact checkpoint hashes, package versions and
license copies in a new manifest. Runtime compatibility and RT–RNA performance
remain untested by this inventory; the existing Boltz success is protein-complex
evidence only.

## Native gates and queued unchanged baselines

RFD3NA native CPU gate 432701 passed with 80 protein and 40 RNA residues and
zero fixed sequence or coordinate atoms. Its source snapshot is preserved for
IBEX pilot 56939203. RFD4 CPU gate 432730 passed strict paired-model loading,
all-free conditioning, CIF round-trip, and exact equality of three native feature
encoders after changing both sequences and coordinates. Its development input
uses 80 observed RT residues and 38 processed RNA nucleotides from 9E8Z; all
identity and coordinate fields are masked. This is not a full functional RT or
precursor design.

RFD4 pilot 56939612 is a distinct released-model baseline. Both one-sample GPU
jobs request one generic A100, 8 CPUs, 64 GiB and 30 minutes, and preserve their
audited source copies. No duplicate ORIX GPU jobs were submitted. These remain
feasibility tests with different 120/118-residue inputs; the scientific benchmark
must use matched cases.

The original IBEX installer 56938675 encountered slow downloads. An independent
3.88 GB archive of ORIX's completed package cache was restored and used by CPU
job 56940546, which completed in 107 seconds with both pinned environments and
the native RFD3NA gate passing. The strict offline attempt 56940313 failed on
Hatchling build metadata; its partial prefix is retained. The successful fallback
allowed that small metadata request while reusing the exact locked runtime.

The guarded switch in `scripts/switch_joint_runtime.py` is read-only by default.
It refuses to alter a running original installer, preserves any partial original
prefixes and native receipts, verifies fallback/source/weight identities, and
updates only the two existing generator jobs and the coordinated RF3 CPU gate.
It never cancels or duplicates jobs. The tracked compute receipt records whether
this switch has actually run; no model weights or sampling settings change.

The separate CPU backward smoke 432802 completed in 62 seconds: both protein
and RNA loss gradients were nonzero, the autoencoder remained frozen, and no
optimizer step or trained adapter was saved. This verifies the native training
API, not adaptation quality.

IBEX current Slurm configuration permits 60 minutes of overtime, with a 30-second
kill grace. Thus the original 60-minute installer can remain active for up to
approximately two hours. Elapsed requested time alone is not evidence that its
paths can be safely replaced; the switch requires definitive terminal accounting
and absence from the user queue.

The adopted runtime route avoids modifying the active installer: original pending
GPU jobs 56939203 and 56939612 are held, and replacements 56941578 and 56941579
use the successful cached environment prefixes directly. Each has identical
weights, source snapshots, sampling and resources, with distinct job-based output
paths. The alias switch remains unapplied. The completed fallback had left Slurm
controller memory, so a completed-job dependency was rejected; successful
accounting and native receipts were verified before submitting the replacements.

The first full-length CPU gate 56941250 failed on duplicate PDB atom serials
across appended fixture chains; its log is retained. This failure precedes native
model conditioning evaluation and requires a narrow parser-fixture correction.

Corrected RFD4 CPU gate 56941647 completed in 82 seconds: joint 585-aa protein
and 129-nt RNA, protein-only 585 aa, and RNA-only 225 nt all passed with zero
native feature differences under identity and coordinate perturbation. The
physical protein fixture is beta-galactosidase, not an RT; all fixture identities
and coordinates are hidden. These are input-leakage checks, not generated design
quality results. Separate RFD3NA gates use a new immutable module snapshot,
leaving the queued pilot's reviewed source untouched.
