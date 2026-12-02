# Frozen retron Boltz2 prediction workflow

The panel contains 33 training and 16 validation protein–RNA pairs selected before prediction. The protein is a predicted complete coding sequence; the RNA is a covariance-model matched region, not a complete native precursor. Predictions are pseudo-labels and never experimental binding observations. Experimental native controls use a separate manifest and never enter the adaptation training set.

`configs/joint_codesign/boltz_prediction_v1.json` fixes seed 17 independently per case, one sample/rank zero, three recycles, 200 diffusion steps and the unchanged Boltz2 model. `configs/joint_codesign/boltz_quality_filter_v1.json` fixes the confidence and interface criteria before outcomes. Failed cases and zero qualifying cases remain results; there is no best-sample selection or threshold adjustment.

## Isolated environment and cache

The IBEX CPU preparation job uses `configs/environments/boltz2-pixi.toml`; the resolved dependency graph is `configs/environments/boltz2-pixi.lock`. For replay, copy these to the isolated environment directory as `pixi.toml` and `pixi.lock`, then run `pixi install --locked`. The initial installation resolved this lock once; its import and installed-source audit is retained separately. No shared environment is modified.

The confidence checkpoint is pinned to Hugging Face `boltz-community/boltz-2` revision `6fdef46d763fee7fbb83ca5501ccceff43b85607`, SHA256 `090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1`. The selective molecule cache contains the 31 canonical polymer/unknown residue files, copied from the existing Boltz cache and individually hashed. These molecule files have not been independently compared with a freshly downloaded upstream archive. The unused affinity checkpoint and complete molecule archive are not needed by this binary sequence-only workflow.

`stage_boltz_cache_manifest.py` records this distinction. `run_boltz_case.py --phase cache` verifies every staged file by SHA256 on CPU. Prediction checks the cache manifest and exact file size/modification time against that private CPU-verified cache. Its only upstream replacement is an offline downloader that verifies the cache; model and sampling code are unchanged. Network downloads are forbidden by the runner.

## Preparation, inference and assessment

1. Submit `scripts/hpc/ibex_boltz_prepare.sbatch` for the isolated environment and import audit. Retain its resolved lock and source hashes.
2. Submit `scripts/hpc/ibex_boltz_inputs.sbatch` after successful installation. This prepares all 49 cases on CPU and binds every processed file to a SHA256 inventory.
3. Submit `scripts/hpc/ibex_boltz_pilot.sbatch` only after the preparation/review checks pass. The pilot is the largest training case: 586 amino acids and 133 RNA nucleotides. It measures actual GPU allocation, peak memory and runtime. No GPU time is used to download weights or prepare inputs.
4. Predict the remaining panel using the same driver, settings and prepared root. Existing attempts, including interrupted attempts, are preserved rather than silently retried. The driver writes a running receipt before model inference and finalizes it afterward; scheduler termination therefore remains visible.
5. Run `run_boltz_panel.py --phase assess --selection all` against the frozen panel and output root. Assessments verify structure hashes and emit `qualified_all_manifest.json`, including structure and filter-receipt hashes, original pair/group/split identities and source scope. The same independent geometry evaluator is used for all cases.

The driver command is:

```sh
PYTHONPATH=src python scripts/run_boltz_panel.py --phase prepare --manifest data/structure_reference/boltz_panel_v1/manifest.json --cache checkpoints/boltz2 --output outputs/joint-boltz-panel-v1
```

Replace `prepare` with `predict` or `assess` for later stages; use `--selection pilot` for the initial measurement. Native experimental controls use `--native-controls` with `data/structure_reference/transfer_panel_v1/manifest.json` and a separate output directory. Their observed target atoms are compared after a single complex-consistent rigid transform, with missing-atom coverage explicit. Omitted product DNA and effector partners limit interpretation of binary predictions.

The configuration reports the precision selected by the inspected upstream Boltz2 code (`bf16-mixed`); this is not represented as an independently observed precision trace. GPU utilization samples, actual hardware/software and source identities are preserved with execution receipts. The full panel runs on IBEX; an ORIX long job would require a separate utilization pilot under its policy.
