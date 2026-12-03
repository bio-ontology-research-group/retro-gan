# Primary RF3 input increment

The refreshed index reconciles 48 unchanged RFD4 outputs, 18 unchanged RFD3 outputs and 17 LigandMPNN redesigns. All 83 generated structures were independently decoded and matched the recorded sequences and lengths. Existing checksum and exact-cascade-parent checks passed. The immutable earlier index and all existing prediction registrations are preserved.

The frozen denominator remains 200 paired rows, 56 monomer components and 104 RF3 rows. The RF3 ledger contains 33 already registered predictions, 24 unavailable primary adapted rows, 28 other unavailable rows and **19 newly available sequence pairs**. The new inputs comprise eight unchanged RFD3 pairs, nine cascade pairs and two independently assembled RFD4 pairs. Their sequence hashes differ from all 33 already registered pairs.

The 19 native preparation commands contain sequences only. Three joint RFD3 CIFs and four backbone-only LigandMPNN protein/RNA scaffolds are reserved for downstream assessment. The other 12 rows are independent pairs or swaps without a joint generator pose. Preserve separate contact metrics for the backbone-only cascade and all-atom RFD3 scaffolds.

The [CPU proposal](../../configs/hpc/rf3_primary_fixed104_increment_v1.proposal.json) binds the fresh manifest `846e3427069b53f729fe7630fccbeec54b40080883691215af0caa8e2b44b3b9`, fixed ledger and 19 input hashes. The pinned IBEX launcher and its source manifest match the established workflow. The proposed allocation is eight CPUs and 32 GiB for up to 20 minutes. No native preparation or prediction was submitted.
