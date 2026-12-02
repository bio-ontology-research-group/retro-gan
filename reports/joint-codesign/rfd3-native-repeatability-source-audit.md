# Native RFD3 repeatability: bounded source audit

The failed first GPU optimization proof also provides an unchanged-native control: the proposed shortcut fell back to the original implementation, yet the two completed samplers produced different structures. A CUDA mean reduction outside the initializer is a concrete, source-supported cause candidate. The first divergent operation has **not** been observed, so this audit does not establish causation or approve an optimization.

## Observed evidence

Experiment `56961354`, retained under `outputs/software-validation/rfd3-zero-mask-gpu-56961354/validation`, used two fresh native engines on an A100-SXM4-80GB with Torch `2.11.0+cu128`, seed 17, 200 steps, 80 protein residues and 40 RNA nucleotides. The candidate recorded zero fast calls and one native fallback because actual motif positions were BF16. The failed receipt remains failed.

This audit independently compared both saved receipts: initializer input tensor records, all initializer output tensor records, initial model-state hashes, and all four initializer/sampler boundary RNG records are exactly equal. The parent's raw-output audit found 8 of 80 protein identities changed, all 40 RNA identities unchanged, and approximately 0.233 Å RMS coordinate difference over common atoms. These output differences are not evidence that the shortcut changed the model: the shortcut never executed. They also do not prove that the revised shortcut is equivalent.

## Concrete native operations

All native references below use pristine Foundry commit `1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb`, under `models/rfd3na/src/rfd3na/`.

1. **Strongest cause candidate: CUDA indexed mean.** `model/layers/blocks.py:243–262`, `LinearEmbedWithPool.forward`, projects noisy atom coordinates and calls `Tensor.index_reduce(..., "mean", include_self=False)` with repeated atom-to-token indices. `model/RFD3_diffusion_module.py:215` invokes this during each denoising forward, downstream of the initializer. PyTorch 2.11 documents CUDA nondeterminism for this operation; its exact version's CUDA implementation calls `alertNotDeterministic("index_reduce_cuda")`, and the mean branch accumulates values before dividing by counts. This establishes a real nondeterministic operation on the relevant code path, **not** that it was the first source of this particular divergence. [PyTorch 2.11 documentation](https://docs.pytorch.org/docs/2.11/generated/torch.Tensor.index_reduce_.html), [version-pinned CUDA implementation, lines 1180–1189 and 1343–1360](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/Indexing.cu#L1180).

2. **Potential amplification: changing attention neighbours.** `RFD3_diffusion_module.py:195` rebuilds neighbour indices from current noisy coordinates. `model/layers/block_utils.py:199,418` uses `cdist` and `topk`. Small coordinate differences can change neighbour membership/order; tied indices are not guaranteed stable by PyTorch. This is a plausible amplifier and additional candidate, not a measured first divergence. [PyTorch 2.11 topk documentation](https://docs.pytorch.org/docs/2.11/generated/torch.topk.html).

3. **Discrete final sequence readout.** The actual configuration has `read_sequence_from_sequence_head=false`. `trainer/trainer_utils.py:201–270` classifies virtual atoms with a 0.5 Å distance threshold, then chooses residue identities from the retained atom pattern. Coordinate changes near that boundary can change sequence identities without a different sequence-head decision. Distances for the eight changed residues have not been traced, so that specific explanation remains unconfirmed.

4. **What this review does not support.** Native local attention sets `use_kernel=False` (`attention.py:280`) and executes explicit gather/einsum/softmax operations. There is no evidence here for blaming FlashAttention. Coordinate realignment/random rotation is disabled in the saved configuration. The random interchain-padding branch requires more than three chains and is not the two-chain path. Initial and per-step Gaussian noise uses default Torch RNG calls; no separate generator was found in the reviewed sampler path. Matching boundary RNG states does not prove equality of every intermediate draw, but there is no positive evidence for an untracked RNG as the cause. Integer-valued counting scatters and an unused pair-feature scatter definition should not be treated as demonstrated floating-feature causes.

## Prospective validation proposal — not applied

Keep the queued second proof and its strict comparison unchanged. Any mismatch remains a failure under its declared criterion, with no rewritten receipt. A revised criterion would require a separate prospective protocol addendum.

For that addendum, test the changed computation at its actual boundary: run original and shortcut full initializers on identical actual BF16 features and the same checkpoint, restore RNG before each branch, and require exact equality of every output tensor, dtype, shape, layout/stride and relevant input/state side effect. Require the shortcut to execute exactly once, preserve the learned `process_pll → pool → project_pll` operations, preserve weights/RNG, and restore its instance override. Include native/native repetitions to distinguish repeatability from transformation equivalence. This boundary proof plus unchanged downstream source is more directly relevant than requiring two nondeterministic complete sampler invocations to reproduce identical final bits. Finite-precision algebra and runtime guard coverage remain required; matching two approximate final structures alone is insufficient.

If isolation is still needed, first capture an identical denoiser input and repeatedly evaluate the indexed-mean operator, its projected input, and the first denoiser output; trace neighbour indices and per-step random tensors until the first divergence. A separate deterministic software diagnostic could enable strict deterministic-algorithm checking in **both** branches, but Torch 2.11's source indicates the indexed mean will raise rather than automatically become deterministic. Any ordered-reduction replacement would therefore need separate review, apply identically to both diagnostic branches, and remain excluded from production inference. No tolerance should be fitted to the observed 0.233 Å difference. [PyTorch deterministic-algorithm contract](https://docs.pytorch.org/docs/2.11/generated/torch.use_deterministic_algorithms.html).

No model, source, setting, job, acceptance criterion or production policy was changed during this investigation.

## Native source fingerprints

```text
blocks.py                 0d46006a53adf7b5e6d01fca4b704365f0448dcd092ab095a9ebf9aeee3b7244
RFD3_diffusion_module.py  778bffe936aad8bd38f6fb3b2ebed0971e444103f5083b40dc9b93a7b9470f8d
block_utils.py            31101676823a1b69040aa7acb23f5bc53668bc0a95316575e84cef0763a07222
attention.py              52d8bb20d9afa7f20907da105baffcdb29424ad9eb6ae742b710dc3af7ed4399
trainer_utils.py          459e1c3f0da1859824e512d4da6b0da72248a4c9907b2fb35fc1b691a21abc82
inference_sampler.py      0fd4a92b3c32d32f3dcc186896b8e638842042199dac5a8f8136412d9dc9e85d
```
