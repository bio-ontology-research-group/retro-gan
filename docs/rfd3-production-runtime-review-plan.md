# Review plan for the guarded RFD3 benchmark runtime

The full-size capacity draw is queued, and production remains disabled. The new implementation must preserve the frozen scientific benchmark while identifying the changed execution wrapper explicitly. This document specifies the parent review; it is not launch authorization.

## Fixed scope

The current frozen plan contains 48 raw RFD3 draws: 32 joint, eight protein-only and eight RNA-only. The original 585-residue/129-nucleotide pilot and the prospective 467-residue/225-nucleotide capacity draw account for two of the joint draws. Register their actual receipts once; never generate replacements. The remaining 46 draws use their exact declared inputs, modes and seeds. Monomer seeds are independently declared integers, not the four joint seeds. Maximum padded size across all 48 draws is 11,713 atoms.

Keep the plan, common protocol, running capacity snapshot, historical dispatcher and queued RFD4 snapshot unchanged. The new pending addendum must start with a null capacity receipt and production disabled. The earlier addendum remains historical.

## Evidence required before activation

- The independently reviewed initializer-boundary proof must retain its exact receipt, helper, protocol, source, checkpoint and Torch identities. Its scope is the initializer; complete sampling is not claimed to be bitwise reproducible.
- The actual capacity execution must complete the unchanged 200-step draw and produce exactly one valid 467-residue protein plus 225-nucleotide RNA. Check artifact hashes, full sequence/coordinate extraction, actual 11,713 transformed atoms, zero fixed sequence/coordinate masks, zero motif coordinates, one shortcut call without fallback, both learned dense operations, restored override, normalized native configuration and measured GPU memory. A success flag alone is insufficient.
- The original H200 pilot must retain its original unoptimized implementation identity. The new runtime must record its actual wrapper hash plus helper, proof and addendum hashes; the historical wrapper hash is only a reference.
- Parent review of the actual capacity result and the final production implementation is required before a separate activation record or launch.

## Required implementation checks

Derive each draw from the immutable dispatch mapping, rather than accepting arbitrary lengths or modes. Bind its actual CPU preparation and native parser receipt. Preserve native checkpoint, model precision, all-free conditioning, 200 steps, one sample and default memory mode. Keep `PYTHONHASHSEED=17` separate from the declared inference seed.

Use exclusive per-draw reservations, including the two reused draws. Reject already reserved draws, unknown variants, changed inputs, mismatched seeds or runtime, missing/failed capacity evidence and unactivated addenda before sampling. Keep invalid or failed outputs in the planned denominator and never retry for quality.

Monomer extraction must use the existing explicit `monomer=True` path and `valid_single_polymer_design` result. Do not invent an absent partner or classify one-chain outputs using the two-polymer validity flag. Joint outputs require both expected partners.

Focused tests should exercise those rejection paths and both monomer modes. Real capacity and subsequent native execution remain necessary evidence; mocked tests cannot establish memory feasibility or scientific success.

## Resource allowance after the measured capacity result

The completed capacity draw reserved 25,279,070,208 bytes on an A100 with 85,095,874,560 bytes available. Across the fixed cases, the largest padded atom count remains 11,713; the largest token count is 714, compared with 692 in the capacity draw (about 6.5% more token-pair entries). The prospective production allowance is therefore one A100 with at least 40,000,000,000 device bytes, retaining the same native precision and sampling settings. This broadens eligible scheduling nodes without changing the scientific draws. It is a headroom-based resource decision, not a claim that a 40 GB device has already been tested. Record the actual GPU and peak memory for every run; an allocation failure remains a failed planned attempt, with no automatic retry. The historical capacity proof and its 80 GB requirement remain unchanged.
