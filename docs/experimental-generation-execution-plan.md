# Joint protein–RNA model delivery

The supplementary RFD4 training reached the fixed 200-update budget. Update 200 has the lowest recorded loss on the one validation group, from 51.81628 before training to 51.69824 after training. The training process stopped before verifying the frozen base and reloading the selected adapter, so the checkpoint is a candidate for delivery. Native reload, final selection and an adapted joint draw remain pending. [Checkpoint review](../reports/joint-codesign/experimental-rfd4-checkpoint200-parent-review.json)

## Run one approved joint draw

The released RFD4 base and the approved adapter run together. In the ORIX project root, the base repository is `outputs/tools/rfd4-db115afc`, the model bundle is `checkpoints/joint-codesign/rfd4`, and the verified length inputs and CPU receipts are under `outputs/experimental-generation-inputs-v1/inputs`. The prepared training cache is `outputs/experimental-rfd4-fragments-v1-prepared`. All 16 frozen CPU input checks passed. [CPU input audit](../reports/joint-codesign/experimental-generation-inputs-434922-parent-review.json)

Once native reload passes, the planned finalization output is `outputs/experimental-rfd4-fragments-v1-finalized-v4/train`. The inference package needs the two files in its `selected_adapter` directory, the completed `training.json` and `experimental_training.json` receipts, the validation history and finalization evidence, and a final selection receipt produced by `scripts/experimental_rfd4_selection.py`. The approved generation JSON binds the final selection and training cache, the exact draw ID and its CPU receipt, the released checkpoint, an immutable inference snapshot, and a fresh output root. Set `ACTIVATION` to that approved generation JSON. The example ID comes from the frozen plan and still requires workload approval.

Run the existing command from the ORIX project root inside an approved Slurm allocation on one BF16-capable H200. The reviewed driver helper binds Triton to the worker's real CUDA driver. Use the short temporary path shown here so the native DataLoader can open its multiprocessing socket. The command keeps caches and driver evidence in the job's working directory.

```bash
set -euo pipefail
PY=outputs/envs/rfd4/.pixi/envs/default/bin/python
PLAN=outputs/experimental-generation-inventory-v1/generation_plan.json
DRAW=experimental_fragments_v1:supplementary_adapted_RFD4:Eco8:joint:17
SNAPSHOT=$(realpath "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["backends"]["rfd4"]["source_snapshot"])' "${ACTIVATION:?Set the approved generation JSON path}")")
DRIVER_HELPER=outputs/source-audit/experimental-rfd4-training-packed-v4/scripts/hpc/prepare_triton_cuda_driver.py
printf '%s  %s\n' 7d0162adac798f868a49e1ab0c56115e02322243528de2e0e013ae1ec6aa445c "$DRIVER_HELPER" | sha256sum --strict --check
RFD4_WORK="$PWD/work/rfd4-generation/${SLURM_JOB_ID:?Requires an approved Slurm allocation}"
export TMPDIR="/mnt/data/u/hohndor/rg-t/$SLURM_JOB_ID/g"
test "${#TMPDIR}" -le 45
mkdir -p "$TMPDIR" "$RFD4_WORK"
export LOCAL_DRIVE_MOUNT="$RFD4_WORK" XDG_CACHE_HOME="$RFD4_WORK/xdg"
export TORCH_HOME="$RFD4_WORK/torch" TORCHINDUCTOR_CACHE_DIR="$RFD4_WORK/inductor"
export TRITON_CACHE_DIR="$RFD4_WORK/triton" TRITON_LIBCUDA_PATH="$RFD4_WORK/cuda-driver"
export CUDA_CACHE_PATH="$RFD4_WORK/cuda" HF_HOME="$RFD4_WORK/huggingface"
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
"$PY" -B "$DRIVER_HELPER" --directory "$TRITON_LIBCUDA_PATH" \
  --output "$RFD4_WORK/device.json" --max-updates 200
"$PY" "$SNAPSHOT/scripts/run_experimental_generation.py" \
  --plan "$PLAN" --activation "$ACTIVATION" --attempt-id "$DRAW"
```

The command performs one 60-step full-noise joint draw with both sequences and coordinates free. Check the printed `"valid": true` field. The attempt directory under the configured output root contains `attempt.json` with the generated protein and RNA sequences, their hashes and the joint CIF path. The CIF contains both chains' coordinates. The execution and resolved-runtime receipts bind the adapter weights and record the full-noise call. Preserve failed attempts in place. The current entry point accepts only approved IDs and lengths from the frozen benchmark. [Frozen protocol](experimental-fragments-v1-protocol.md)

## Interpret the comparisons

The supplementary study uses five previously exposed experimental groups, split into three for training, one for validation and one for evaluation. Adapted and pristine RFD4 use the same fragment lengths, masks, seeds and sampling settings. The unchanged dense RFD3 baseline uses the same fragment lengths and seeds with its own frozen 200-step schedule. The frozen 80 paired rows include 30 joint pairs, 20 independently generated pairs and 30 seed-based swaps. The swaps reuse outputs. The two biological groups with the same 308-residue/41-nucleotide lengths share nominal stochastic settings and are counted accordingly. All ten dense RFD3 draws and both Ec83 pristine RFD4 joint draws have completed. [Current benchmark evidence](../reports/joint-codesign-control-results.md), [pristine seed 17](../reports/joint-codesign/experimental-rfd4-packed-436229-result.json), [pristine seed 23](../reports/joint-codesign/experimental-rfd4-packed-436253-result.json)

The fixed RF3 panel refolds 45 sequence pairs without experimental coordinates, templates or alignments. Agreement with observed binary fragments is a calibration of structural accuracy on those fragments. Agreement with generated joint CIFs measures scaffold self-consistency. Independently paired and swapped sequences carry no joint generator pose. The separate, pending native-loss comparison scores pristine and the selected adapter on the same observed inputs and fixed noise levels, retaining the group and split labels. [RF3 assessment](../reports/joint-codesign/supplementary-rf3-assessment-proposal.md)

The primary catalog benchmark has a separate 200-row plan. It uses unchanged RFD4, raw RFD3 and downstream LigandMPNN protein redesign. LigandMPNN reuses the RFD3 RNA sequence and coordinates and preserves the protein backbone. The primary adapted condition remains unavailable because neither teacher condition produced a qualifying training structure. The five-fragment adapter does not populate those rows. Sequence profiles and geometric diagnostics do not demonstrate binding, activity or unseen-family generalization. [Primary benchmark and assessment](../reports/joint-codesign/ibex-rfd3-progress-and-assessment-20261203.md)
