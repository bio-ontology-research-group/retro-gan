# Joint-design structural controls: interim results

All seven preselected experimental controls now have completed RF3 GPU predictions. The fixed sequence-only, binary protein–RNA setup recovered at most 8% of observed native contacts in any case. This limits its usefulness as an interface validator under these conditions; it does not establish that RF3 fails generally. These are checks of the structure evaluator, not outputs from a retron-adapted generator.

| Experimental system | Evaluation role | Contacts recovered | RNA displacement |
| --- | --- | --- | --- |
| Ec83 | Exposed development | 1 of 117 | 28.32 Å |
| Eco1/Ec86 | Structural transfer | 8 of 106 | 35.12 Å |
| Eco2/Ec67 | Structural transfer | 0 of 129 | 54.44 Å |
| Eco7/Ec78 | Structural transfer | 0 of 129 | 28.10 Å |
| Eco8 | Structural transfer | 6 of 95 | 42.47 Å |
| ATPase-associated IA | Structural transfer | 4 of 95 | 36.36 Å |
| Kva2 IX | Structural transfer | 3 of 94 | 50.50 Å |

RNA displacement is C4′ backbone RMSD after fitting only the observed protein Cα positions with a proper rigid transform. Contacts use a 4.5 Å heavy-atom distance cutoff and the same experimentally observed atom mask in reference and prediction. Every case preserves the full requested sequences and all available reference backbone anchors. The parent independently recomputed alignment errors and contacts and verified prediction/assessment artifact hashes; one terminal protein OXT atom absent from the Kva2 prediction is excluded from both contact masks. See the [independent seven-case review](joint-codesign/rf3-all7-parent-review.json) and [complete assessment](joint-codesign/rf3-controls-assessment-56951822.json).

Each case used one sample, seed 17, ten recycles, and 50 diffusion steps with the unchanged RF3 checkpoint. No MSA, template, reference coordinates, or experimental assembly partners were supplied. Foundation-model pretraining exposure is unknown; structural-transfer labels do not imply unseen sequences. No case was replaced or resampled after observing its result.

The binary inputs omit native biological context. These references contain product RNA–DNA assemblies, not established isolated full-precursor recognition complexes. The frozen inventory represents 38 cached RT–RNA structures in seven homology groups, rather than 38 independent examples; a keyword-based inventory is not an exhaustive homology search. Additional RNA fragments, DNA, effectors and neighboring RT subunits can contribute to the experimental interfaces. These omissions and absent evolutionary alignments are plausible limitations, not established causes of the prediction errors. The training-only alignment calibration remains a separate condition, with the original predictions retained and no changes to their thresholds or evaluation roles.

The official RF3 installation positive control passed on the bundled 5vht protein dimer with its supplied protein alignments. All five fixed samples were retained; the native top-ranked output had pTM 0.905893 against the predeclared threshold greater than 0.8. The parent independently checked every output hash, the native selected sample, finite coordinates, and both 99-residue chains including their noncanonical PBF residues. This confirms the installation meets the upstream confidence check, not experimental structural accuracy or retron-interface accuracy. Its native five-sample settings and bundled alignments differ from the fixed retron evaluator, whose results above remain unchanged. See the [positive-control review](joint-codesign/rf3-positive-parent-result-review.json).

For the exposed Ec83 control, the primary GPU prediction recovered 1 of 117 contacts in 37.3 seconds. Independent protein-only and RNA-only backbone fits give 23.14 Å and 17.72 Å RMSD respectively; native interface confidence was 0.338 and the native clash flag was true. A separate CPU FP32 execution completed in 19 minutes 35 seconds and also performed poorly: 5 of 117 contacts, protein-only RMSD 16.30 Å and protein-aligned RNA RMSD 28.17 Å. The [CPU review](joint-codesign/rf3-cpu-433306-parent-review.json) validates execution on another device, not an alternative selected result. A shared numerical seed does not guarantee identical CPU/CUDA random draws, so differences cannot be attributed solely to precision.

The corrected Boltz resource pilot produced a complete prediction for the largest frozen training case (586 protein residues and 133 RNA residues) in 93 seconds, with 8.37 GB peak reserved GPU memory. It failed all three frozen confidence thresholds: mean protein pLDDT 0.301 versus required 0.70, mean RNA pLDDT 0.419 versus 0.60, and the lower directed interface confidence 0.136 versus 0.60. The [independent review](joint-codesign/boltz-pilot-56951614-parent-review.json) verifies exact sequences, artifacts and confidence calculations. This establishes resource feasibility, not a usable training structure; the case remains excluded from qualified pseudo-labels. The earlier Boltz attempt failed during command parsing before prediction and is retained separately.

The remaining 48 Boltz predictions have started, with assessment of all 49 fixed natural pairs scheduled afterwards. Retron adaptation and the matched generator benchmark remain incomplete; no experimentally measured binding or activity has been established.
