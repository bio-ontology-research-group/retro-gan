# Interim supplementary joint protein–RNA adapter

This LoRA adapter adapts RFD4-Proteina to jointly generate protein and RNA fragment sequences and their 3D coordinates. The two adapter files are intended for the pinned native RFD4 runtime with its released base model. The release identity, checksums and source references are recorded in the bundle manifest.

## Training and selection

Training used three observed experimental fragment groups. A fourth group determined checkpoint selection and a fifth was reserved for evaluation after selection. All five groups had been previously exposed. Inputs represent observed fragments and their masks. The selected state is update 200, with LoRA rank 8, alpha 16 and PEFT 0.21.3. Validation loss was 51.81628 before adaptation and 51.69824 at update 200. During recovery the reconstructed frozen-base hash matched the initial frozen-base hash, and the selected adapter reproduced all nine fixed-noise validation losses exactly.

Eco8 was held out from adaptation. On that one group, native loss decreased from 50.51618 to 50.43722, about 0.156% relative. Its RNA latent diagnostic worsened despite an improvement in the RNA coordinate diagnostic. These are model-loss diagnostics on previously exposed fragments. The generation and structural benchmarks are in progress.

## Use with the existing runtime

Keep `adapter_config.json` and `adapter_model.safetensors` in one directory. Use the exact RFD4-Proteina code and base checkpoint revisions in the manifest. The native runtime accepts that directory as its `adapter_path` and loads the adapter with the model's PEFT loader. In the benchmark checkout, use the existing supplementary generation runner with a reviewed activation for a pending attempt. That runner checks selection, the original training preparation and the loaded adapter hashes. See `docs/experimental-generation-execution-plan.md` in the benchmark repository for its prerequisites.

The bundle includes original receipts for audit. Paths recorded inside those historical receipts refer to their original workspace. Benchmark reproduction uses the original prepared inputs and runtime separately.

## Scope

This artifact is supplementary to the primary catalog study. The primary benchmark has no qualifying adapted model. The adapter's results describe fragment generation and native loss. Full precursors, binding, activity and generalization to unseen families remain unverified.
