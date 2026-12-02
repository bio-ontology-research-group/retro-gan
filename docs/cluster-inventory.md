# Cluster and catalog inventory

Observed 2 December 2026 using read-only metadata inspection. Earlier skill notes contain stale partition/GPU labels; the values below were read live.

## Shaheen III

SSH alias `shaheen` works through the existing master connection. Account `k10018` can submit jobs; a `sbatch --test-only` shared-partition request succeeded. Current scratch usage is 5.60 TiB of 11 TiB and 346,167 of 1,024,000 files. No previous project files were modified.

`shared` supports jobs up to 24 hours with 1,024 MB maximum memory per CPU. The first request used **16 CPUs, 16 GiB and one hour**, but its pending reason revealed an additional shared-QoS limit of **eight CPUs per job** that `sbatch --test-only` did not catch. An eight-CPU/eight-GiB request is needed for this partition; current job adjustment is recorded below. No runtime estimate is claimed. A local 1,928-reference calibration took 2.4 seconds on four CPUs, but is too small to extrapolate confidently to the complete catalog. `workq` allocates an entire 192-core node and is unnecessary for one profile scan.

The available HMMER implementation is **pyhmmer 0.12.3**, mounted read-only using:

```
/project/k10018/sw/sqsh/with-sqsh /project/k10018/sw/envs/pyhmmer/bin/python
```

These software directories appear empty before the SquashFS mount wrapper runs. The first wrapper invocation may take about a minute. Do not install packages into the frozen shared environment. The project uses only pyhmmer and standard-library Python for this scan.

### Sequence and provenance inputs

- v9.1 frozen release: `/scratch/project/k10018/gspa-v3/gspa-v9.1/release/`. Contains predictions/reports, not the sequence FASTA.
- Deployment representative FASTA: `/scratch/project/k10018/gspa-v3/gspa-v9.0/work/cohorts/v90_plan_reps_target.faa`, 479 MB. IDs are protein family IDs, not genomic gene IDs. This is the representative set used for v9.0/v9.1 deployment, not all v8 planetary families.
- Target family table: same directory, `v90_plan_target_fams.parquet` and `.txt`.
- Deployment genomes: `/scratch/project/k10018/gspa-v3/gspa-v9.0/work/plan_deploy_in/v90_plan_genomes_meta.tsv`.
- Gene membership and coordinates: `/scratch/project/k10018/gspa-v3/gspa-v8.0/work/all_v8_genes/*.parquet`. Schema includes `gene_uid, genome_id, source_db, fam_id, contig_id, start_bp, end_bp, strand, aa_len, match_fident`, taxonomy and cohort flags. Six GTDB/EQ tables form the deployment subset; additional SPIRE, MGnify and ATB tables extend discovery beyond it. The full index receipt reports 1.472 billion genes across 476,338 genomes, so do not materialize it on a login node.
- Genome metadata: `/scratch/project/k10018/gspa-v3/gspa-v8.0/release/v80_genome_catalog.parquet`.
- Original representative protein sources: `/scratch/project/k10018/gspa-v3/gspa-v8.0/work/ref_db/gspa_ref_10M.faa` and `work/planetary_novel_P_reps.faa.gz`.
- SPIRE nucleotide archive: `/scratch/project/k10018/gspa-v3/family-evidence-spacedust68/work/step15_gtdb_spire/spire_representative_genomes.tar`, 81 GB, confirmed present.
- Other nucleotide-source paths are documented in existing extraction code: MGnify blobs at `gspa-v8.0/mgnify_all18/blobs`; EQ dereplicated MAGs at `/project/k10018/empty-quarter/data/catalog/mags/dereplicated`; EQ refined bin archive at `/project/k10018/empty-quarter/data/mobilome/tars/refined_bins_all.tar`; ATB archives at `/project/k10018/allthebacteria/archives`. These paths were read from code; their full availability was not tested.

### Existing retron candidates are not confirmed RNA pairs

`/scratch/project/k10018/gspa-v3/gspa-v8.0/work/stage6_context/v80_retron_tripartite_rna_targets.parquet` contains **688 candidate entries, 181 RT families, 685 unique RNA strings and 686 genomes**. The paired RT-effector table contains 1,508 family-pair associations and 313 RT families according to its saved report. These are different units and must not be summed.

The prior method starts from generic RT-family annotations, looks for adjacent genes with an intergenic spacer, extracts a DNA segment and scores inverted repeats. Therefore non-retron RTs and unrelated spacers may be included. It is not a covariance-model RNA annotation. The retained table has RNA source genome but drops exact contig/coordinates and does not retain the exact locus RT protein. It must be treated as candidate evidence, excluded from positive pair training until revalidated and remapped. The underlying gene index retains locus coordinates for recovery.

Source code reviewed: `/scratch/project/k10018/gspa-v3/gspa-v8.0/code/v80_step6a_planetary_context_and_retrons.py`.

## ORIX

Current partitions: `pi-hohndor` permits account/QoS `pi-hohndor`, contains H200 GPUs and has a 72-hour limit. Shared `batch-h100`/`batch-h200` have 24-hour limits; `freecycle-h100`/`freecycle-h200` also 24 hours. Actual GPU types are `nvidia_h200` and `nvidia_h100_80gb_hbm3`, not the older short names in skill notes.

A working existing environment is:

```
$HOME/.pixi/bin/pixi run --manifest-path $HOME/pixi-envs/gspa-glm/pixi.toml python
```

Current unrelated v9.2 inference jobs use account/partition/QoS `pi-hohndor`, `--gres=gpu:nvidia_h200:1`, eight CPUs and 64 GiB. Four such GPU jobs were running at inspection time; none was changed or cancelled. Their exact installed Torch/package versions should be checked before selecting this environment for retron embeddings.

Suggested first GPU pilot resources: one H200, eight CPUs, 64 GiB, **15 minutes**, with all weights/data downloaded before allocation. Measure utilization on the allocated GPU during useful work. Do not submit a long ORIX run unless every requested GPU sustains at least 75% utilization. Do not pad a small task with artificial compute. CPU download/preparation can use `cpu-only` (three-hour limit) or local/Shaheen resources; it must not hold a GPU.

## Scan validation and proposed launch

`scan_retron_rt.py` was tested with pyhmmer 0.12.3 on all 1,928 released Mestre references. Results reproduce the pipeline README exactly: all 1,928 pass E-value 1e-10, 1,733 pass 160 bits, and 195 remain significant below 160 bits. Profile and reference SHA-256 values match the published README. Duplicate FASTA identifiers are rejected; inclusive E-value/score boundary tests pass. Every retained hit has domain coordinates and source checksums; no hit is a binding label.

Proposed deployment root: `/scratch/project/k10018/retro-gan`. Copy project source to `code/`, the two released profile/reference files to `data/reference/`, and create `logs/` before submission. First use the same sbatch with `--time=00:10:00` and the 1,928 reference FASTA; inspect its summary, then run the full catalog:

```
sbatch --parsable scripts/hpc/shaheen_rt_scan.sbatch \
  /scratch/project/k10018/retro-gan/code \
  /scratch/project/k10018/retro-gan/data/reference/general_retron_RT.hmm \
  /scratch/project/k10018/gspa-v3/gspa-v9.0/work/cohorts/v90_plan_reps_target.faa \
  /scratch/project/k10018/retro-gan/runs/v91_rt_scan_20261202
```

This command must be issued from the deployed project code root. A successful scan still requires member recovery, exact RT sequence recovery and RNA boundary detection before its candidates become training pairs.

### Submitted run

With parent review approval, job **16385145** was submitted on 2 December 2026 to `shared`, using the exact catalog command above, 16 CPUs and 16 GiB. Released HMM/reference checksums were verified after staging. Local source/script checksums and submission details are in `configs/hpc/launch-20261202.json`. The raw internal 688-row candidate table and provenance are saved under ignored `data/raw/internal_v80/`.

Submission initially remained pending with `QOSMaxCpuPerJobLimit`. `sacctmgr show qos shared` reports `MaxTRES=cpu=8`; test-only submission is insufficient to detect this scheduling restriction.

The same pending job was updated with `scontrol update JobId=16385145 NumCPUs=8 CPUsPerTask=8 MinMemoryNode=8192`; scripts/config now request eight CPUs/eight GiB. No other jobs were changed.

### Startup diagnosis and corrected launch

Job 16385145 terminated with signal 9 before Python scanning started. Accounting recorded only 18 MB batch / 9 MB task RSS; this does not establish an OOM cause. The shared wrapper had attempted to mount 33 unrelated software/data images. A project-local mounts list containing only `pyhmmer.sqsh` was then used via `EQ_SQSH_DIR`; no shared software was changed. Calibration job **16385522 completed successfully** in 16 seconds and reproduced all reference counts. Corrected full-catalog job **16385587** uses that one-image setup and a fresh output directory ending `_selective`.

### Bounded SPIRE locus recovery

The four SPIRE gene-index shards total 4,060,291,750 bytes (about 3.78 GiB). The proposed next job projects and filters each shard independently with DuckDB, saving all candidate family memberships and per-shard counts while limiting actual nucleotide recovery to the first 100 loci in deterministic genomic order. This shortlist is a biased pipeline test, not a diversity sample. The raw archive is uncompressed tar containing gzipped per-genome FASTA; unwanted members are skipped by seeking rather than decompressing all genomes. All archive access runs under Slurm.

Source gene producer `v80_step3b_extract_and_linclust.py` saves `Pyrodigal Gene.begin` and `.end` directly; [Pyrodigal's primary documentation](https://pyrodigal.readthedocs.io/en/stable/api/genes.html#pyrodigal.Gene) defines these as one-based, end-inclusive. Recovery uses that convention, strands and full DNA IUPAC complements. CDS translation assumes bacterial table 11, preserves uncertainty for partial calls and flags missing starts/stops, internal stops, ambiguous translation and length mismatch against the index. Each recovered locus includes 10,000 bases of genomic context on each side where available, exact coordinates, checksums and source tar member. **RNA sequence and binding labels remain null** until independent annotation. Exact locus RTs must be rescored rather than inheriting a representative's HMM score as their own.

Full scan job 16385587 completed in 69 seconds total walltime (Python scan 5.3 seconds): 1,767,314 representatives, 313 significant hits, 82 at 160 bits and 231 below. Locus recovery job **16385746** was submitted after parent review against those 82 families, with the bounded 100-locus SPIRE scope described above.

### Locus recovery outcome and failure accounting

Job 16385746 completed the member join (5,518 SPIRE gene members across four shards), then received SIGKILL during the second extraction step. An empty extraction JSONL had already been created: Python had started, so the cause cannot be assigned solely to wrapper startup. Memory accounting reported zero RSS for these short tasks and gives no useful OOM evidence. The first extraction retry, job 16385952, then failed cleanly because the previous empty output directory existed; the script intentionally refuses overwrites. Subsequent retries use unique job-suffixed output directories.

Extraction-only job **16386021 completed** in 42 seconds with one wrapper invocation: all **100 loci from 93 genomes and 38 RT families** were recovered. The contexts contain 1,926,739 nucleotides in total. Two calls are marked as contig-edge/partial-status uncertain, one lacks a terminal stop and one has a nonstandard start. No internal-stop, ambiguous-translation or index-length-mismatch flags occurred. These remain candidate contexts with null RNA/binding labels. Results are copied to ignored `data/results/spire_loci_pilot100_20261202/`.

### Infernal availability and next-stage convention

Infernal **1.1.5** was verified with `cmsearch -h` at `/project/k10018/sw/envs/rakpr/annotation/bin/cmsearch`, using a selective `rakpr.sqsh` mount. The RNA job mounts only the pyhmmer and rakpr images. `cmsearch` defaults were checked: reporting E-value 10 and inclusion E-value 0.01. The planned command makes both explicit and follows the published PADLOC wrapper's `-Z 10 --FZ 500 --acc --noali` convention, with all recovered contexts in one FASTA. Model hashes and exact genomic coordinate conversions are retained. An included CM hit is an RNA region, not a complete transcript or verified RT partner. The exact locus proteins are rescored afterwards using the original 1,767,314-protein statistical database size.

After seven RNA-stage tests and real preparation of all 100 contexts against 21 manifest-verified models passed, **CM annotation plus exact-RT rescoring job 16386675** was submitted (eight CPUs, eight GiB, one-hour limit). Exact command parameters and source hashes are recorded in `configs/hpc/rna-stage-20261202.json`. No CM regions are automatically accepted as training positives.

### Completed RNA annotation and exact-RT pilot

Job **16386675 completed successfully** (`0:0`) in 2 minutes 7 seconds. All raw Infernal outputs, model hashes, context mappings, RNA-region records and exact RT rescoring outputs are saved under ignored `data/results/spire_rna_pilot100_20261202/`; final tracked counts are in `configs/hpc/pilot-results-20261202.json` and launch provenance in `configs/hpc/rna-stage-20261202.json`. All 100 recovered proteins pass the RT E-value cutoff using the original catalog database size; 95 pass 160 bits and five remain significant below it.

The 21 covariance models reported 85 regions, of which 70 met the explicit 0.01 inclusion threshold in 60 contexts. Among included hits, one is opposite-strand, 12 overlap the candidate RT CDS, and none is marked truncated (these categories can overlap). Filtering descriptively to included, same-strand, non-CDS-overlapping, nontruncated regions and independently high-scoring exact RTs leaves **57 RNA regions in 50 contexts**. Of those contexts, 43 contain one qualifying region and seven contain two. No known extra pilot RT neighbor or overlapping-context duplication is flagged in this subset, but the full nearby RT inventory is incomplete for every locus: absence of a flagged pilot neighbor is not evidence of a unique partner.

These counts demonstrate practical recovery of RNA-supported candidate loci, not confirmed binding pairs, complete RNA transcripts, or an unbiased yield estimate. No records have been promoted automatically to training positives. The reviewed full-harvest extension is described below.

### Full harvest of the identified SPIRE members

After the successful pilot, a reviewed bounded extension was submitted: **16387440** exports all 5,518 already identified SPIRE members from the four completed small parquet files and extracts their loci in one archive pass; **16387450** waits for successful extraction (`afterok:16387440`) and then annotates all contexts plus independently rescores exact RTs. Each job requests eight CPUs, eight GiB and a one-hour limit. This does not repeat family discovery or expand beyond the 4,950 genomes/81 families already identified. New output roots are `runs/spire_full5518_20261202` and `runs/spire_full5518_rna_20261202`.

The larger CM search uses automatic statistical search space `max(10, 2 × context bases / 1,000,000)` Mb, accounting for both strands; the actual bases and selected value are recorded before search. Thus marginal hits are not inflated by retaining the pilot's fixed 10 Mb on a much larger sequence collection. Filter search space remains 500 Mb; exact RT rescoring retains Z=1,767,314. Source hashes, resource requests and job IDs are saved in `configs/hpc/full-harvest-20261202.json`. Existing pilot outputs remain unchanged. Candidates remain evidence-bearing regions and proteins, not automatically accepted binding pairs.

### Full-harvest failure investigation

The initial running status did not persist: extraction job **16387440 failed with SIGKILL (`0:9`) after 85 seconds**. Its export stage completed successfully, preserving all 5,518 unique gene records from 4,950 genomes. The extractor logged 93 requested genome reads, ending at `specI_v4_01415` (1,290,947 compressed bytes), but left an empty candidate JSONL and no extraction summary. Its stderr is empty. Dependent annotation job **16387450 remains pending with `DependencyNeverSatisfied`**; it has not started. The pilot results remain intact.

Slurm records no explanatory reason or OOM state. Reported maximum RSS is zero and total accounted CPU is only 0.078 seconds despite completed export and genome processing, so these measurements do not establish memory exhaustion. The node is healthy and the one-hour time limit was not reached. Inspection of the SquashFS wrapper found mount/unmount logic, without an explicit timeout or kill command; the wrapper is not proven responsible. Earlier unexplained SIGKILL failures also occurred with this wrapper, while several selective-mount jobs succeeded.

Recommended bounded diagnostic retry: reuse the completed member JSONL, run the stdlib-only extractor with compute-node system Python (without SquashFS), preserve a fresh output path and collect `/usr/bin/time -v` plus process/cgroup evidence. Keep the reviewed eight-CPU/eight-GiB limit until measurements justify changing resources. No retry, cancellation or dependency change was performed during this read-only investigation. Latest failure evidence and the original initial-status record are both preserved in `configs/hpc/full-harvest-20261202.json`.

### Instrumented system-Python retry

Reviewed retry **16392155** runs only extraction with `/usr/bin/python3.11` (3.11.17), avoiding the SquashFS environment entirely. It preserves the completed 5,518-member input and writes to fresh `runs/spire_full5518_system_retry_20261202`. Resources remain eight CPUs/eight GiB/one hour. `/usr/bin/time -v`, per-genome output flushing, status counts, process RSS and available cgroup memory events now provide direct evidence. A regression verifies first-genome output is visible before a forced second-genome failure; another verifies missing-genome records count toward output totals.

At the initial health check, 150 genomes and 162 loci were recovered with 3,730,624 output bytes, process peak RSS 115,476 KiB and zero recorded cgroup OOM events. This passed the previous failure's 93 logged genomes without error. The old zero-byte output is plausibly explained by Python buffering: the filesystem reports a 4 MiB I/O block, larger than the first roughly 100 serialized locus records combined. This explains missing visible output, not the unexplained SIGKILL.

With parent review, the failed empty output directory was preserved as `runs/spire_full5518_20261202/loci-failed-16387440`; the original `loci` path now symlinks to the fresh retry directory. Existing annotation job **16387450** was updated to `afterok:16392155`, verified unfulfilled while extraction was running. No job was cancelled, and annotation cannot start before successful extraction. Monitoring stopped after this healthy initial status; final extraction/annotation outcomes remain unchecked.

### System-Python retry also failed; harvest remains incomplete

The healthy initial status was followed by another unexplained termination: **16392155 failed with SIGKILL (`0:9`) after 83 seconds**, with empty stderr and no final `/usr/bin/time -v` report. Per-genome flushing preserved **533 complete recovered locus records from 495 genomes** (11,954,555 bytes), copied locally to ignored `data/results/spire_full5518_system_retry_20261202/`. There is no extraction success summary. Existing annotation **16387450 is pending with `DependencyNeverSatisfied`** and has not annotated this partial collection.

At the last resource snapshot (475 genomes / 512 records), process peak RSS was 127,192 KiB and current RSS 93,140 KiB; readable cgroup memory was 1,182,326,784 bytes current / 4,429,361,152 bytes peak, with `memory.max=max` and zero OOM/OOM-kill counters. Slurm again reports zero maximum RSS and only 0.080 accounted CPU seconds, no explanatory reason and empty user/admin comments. These observations do not establish an out-of-memory failure. Parent-cgroup events after exit are unavailable from the login node, and no new allocation was started to inspect them.

Repeating the failure without SquashFS rules out that wrapper as a sufficient explanation. Similar termination times across attempts (83–85 seconds) warrant cluster-side investigation of external termination or accounting/process-control behavior; the cause remains unresolved. No more retries, cancellations or resource changes were made. The tracked receipt preserves both failed attempts, initial healthy observations and partial-data hashes. The successful 100-locus pilot remains the completed dataset result; the full 5,518-locus harvest is incomplete.

### Strong evidence for shared-node epilog interference

A later read-only investigation found the configured `/etc/slurm/epilog.sh` contains a same-user cleanup that waits 20 seconds and then runs `killall -9 -u "$SLURM_JOB_USER"` if user processes remain. That command is scoped to the user on the node, not the finishing job's cgroup. Three independent timelines match the expected effect on concurrent jobs on `nid00001`:

- Job 16384683 completed at 10:43:28; retron job 16385145 was killed at 10:43:49 (21 seconds later).
- Job 16387458 completed at 11:17:49; extraction 16387440 was killed at 11:18:10 (21 seconds later).
- Job 16392157 completed at 12:43:46; extraction 16392155 was killed at 12:44:08 (22 seconds later).

All timestamps are the cluster's 2 December 2026 accounting times. The successful 127-second RNA pilot also used `nid00001`, without an overlapping same-user completion in that interval. This is strong evidence for shared-node job cleanup interference, rather than a fixed runtime ceiling or the extraction algorithm. The read-only login-node epilog source and timelines are preserved in ignored `data/logs/shaheen/shared-epilog-diagnosis-20261202.txt`; execution of that exact script on the compute node has not yet been directly traced. No cluster settings or other jobs were changed.

The apparently missing memory/CPU accounting also has an explanation: `JobAcctGatherFrequency=task=600,energy=600` polls at ten-minute intervals, longer than these jobs. Process/cgroup snapshots remain the useful memory evidence. The recommended controlled next trial uses an idle different shared node, explicitly requested with `--nodelist=nid00016`, while retaining eight CPUs/eight GiB and the validated full extraction. Sequential annotation should use the same quiet-node placement. This changes placement, not resource limits or cluster controls.

The relevant accessible epilog excerpt is:

```bash
LO=$(/bin/ps -u ${SLURM_JOB_USER} -o "pid=")
if [[ -n "$LO" ]]
then
    /bin/sleep 20
    /usr/bin/killall -9 -u ${SLURM_JOB_USER}
    /bin/sleep 10
fi
```

Controlled recovery job **16392579** requests `nid00016`, eight CPUs/eight GiB and one hour. It runs system-Python extraction then pooled CM annotation/exact-RT rescoring in a **single allocation**, so there is no inter-stage job epilog. The node was idle with no same-user jobs immediately before submission; the job also refuses same-user collocation at startup and logs the compute-node epilog hash. `nid00016` is reserved by convention for this retron run among our agents, **not a scheduler reservation**: no other retro-gan jobs should use it concurrently. Other users' jobs and cluster settings remain untouched. The older annotation job stays blocked on its failed predecessor.

### Quiet-node convention failed; exclusive scheduling is required

Controlled job 16392579 was killed after 8 minutes 8 seconds, once another same-user job landed on `nid00016`: ordinary shared-partition wait job **16392577** (`--dependency=afterany:16392572 --wrap=true`) ran at 13:06:09–13:06:11; the retron job received SIGKILL at **13:06:32**, exactly 21 seconds after that completion. This fourth matching episode reproduces the epilog-interference mechanism on a different node. A brief two-second job can arrive between monitoring checks, so quiet-node placement is not reliable isolation. The failed run preserved **1,289 recovered loci from 1,192 genomes** (26,685,089 bytes), saved locally without overwriting either earlier partial collection.

The reviewed resource plan therefore uses supported **`workq` exclusive-node scheduling**, eight task CPUs, 64 GiB and a two-hour limit, with both extraction and annotation in one allocation and no requested node. The partition reports `Exclusive=NODE`; the script also explicitly requests `--exclusive`. `sbatch --test-only` accepted the job and reported an allocation of 384 logical processors on one node. This is a scheduler allocation count, not a verified physical-core billing conversion. The initial estimated start was 17:22 cluster time and may change. No cluster controls or other jobs were modified.

The final reviewed submission uses the standard **`debug` partition override** (`--partition=debug`) with the same exclusive script/resources, because all four debug nodes were idle, the user had no debug jobs, and its one-job-per-user limit and four-hour partition limit allow this two-hour diagnostic recovery. Both one-hour and two-hour workq test-only submissions predicted a roughly four-hour queue wait; debug predicted immediate availability. Only the debug job was submitted.

**Job 16392840 started on nid04605**. `scontrol` verifies `Exclusive=NODE`, requested eight task CPUs and 64 GiB, allocated 384 logical processors and 64 GiB. Both stages run inside that one scheduler-isolated allocation. Actual partition override, resources and script hash are recorded in the full-harvest receipt. Existing failed attempts and blocked annotation job remain preserved; no cluster configuration or other jobs were changed.

### Full extraction completed under scheduler isolation

Exclusive job **16392840 recovered all 5,518 loci from all 4,950 requested genomes**, spanning 81 RT families, in approximately 15 minutes. The 98.3 MB JSONL and success summary are copied to ignored `data/results/spire_full5518_exclusive_20261202/loci/`. Context sequences total **78,454,840 bases**. Translation flags include 310 contig-edge calls, 143 missing terminal stops, 142 nonstandard starts and four ambiguous translations; there are no internal-stop or index-length-mismatch flags. These are explicit quality flags, not silently discarded records.

Pooled RNA annotation and exact RT rescoring started in the same exclusive allocation. The automatic two-strand statistical search space for this dataset is **156.90968 Mb**, preserving valid E-value scaling beyond the pilot's 10 Mb floor. Full annotation outcomes are still pending at this checkpoint; the raw recovered loci contain no binding labels.

### Full harvest and annotation completed successfully

**Job 16392840 completed with exit 0:0 in 22 minutes 6 seconds** on the exclusive debug node. Extraction took 14 minutes 44 seconds and the combined annotation stage 7 minutes 21 seconds. Slurm measured peak RSS of 194,196 KiB for extraction and 1,496,936 KiB for annotation; the larger memory allocation provided file-cache headroom rather than compensating for growing Python state. All final artifacts are copied to ignored `data/results/spire_full5518_exclusive_20261202/`, and prepared input/FASTA hashes were verified locally against the stage summaries.

All **5,518 exact RT sequences** pass the E-value cutoff at original catalog Z=1,767,314; **5,318 pass 160 bits**, with 200 significant sequences retained below that score. At the valid pooled RNA search space of **156.90968 Mb**, 21 models report **3,639 regions**, including **2,912 regions in 2,492 contexts** (2,909 unique genomic regions). The descriptive intersection of included, same-strand, non-CDS-overlapping, nontruncated regions with independently high-scoring exact RTs contains **2,531 regions in 2,204 contexts**. Of these, 1,903 contexts contain one qualifying region and 301 contain several; six qualifying regions have known nearby-RT ambiguity and six overlap another context's annotation. Strict training-cohort exclusions, deduplication and homology audits are applied separately by the data pipeline. No records are automatically labeled experimentally confirmed interactions.

The data agent has received the complete artifact paths for candidate export and exhaustive split auditing. Existing failed/partial runs and their provenance remain intact. The old independent annotation job 16387450 remains blocked on a failed predecessor and was not cancelled or released; it consumes no allocation. Future retron CPU work should use the supported exclusive scheduler route while the shared-node epilog behavior persists.

After explicit user approval, obsolete pending annotation job **16387450** was cancelled. It had never started and was blocked on a failed predecessor; completed replacement job 16392840 and all recovered data were unaffected.
