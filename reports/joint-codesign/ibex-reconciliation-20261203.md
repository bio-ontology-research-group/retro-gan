# IBEX benchmark reconciliation, 3 December 2026

At 09:50 UTC the 33 registered RF3 predictions were still queued for scheduler priority. All four associated assessments were waiting on valid `afterany` dependencies. The optimized RFD3 pilot and supplementary dense RFD3 runs had completed with valid output for every planned draw.

## Cancelled and held jobs

Slurm recorded five older input and pilot jobs cancelled at 09:41:45 UTC. All had zero elapsed time and no assigned node.

- 56939203, an early RFD3 pilot.
- 56939673 and 56939676, early Boltz input and pilot jobs.
- 56940434 and 56940437, early RF3 input and pilot jobs.

The existing replacement paths have produced validated structures or inputs. Four legacy jobs remain user-held. These are 56941578 and 56941579 (earlier RFD3 and RFD4 pilots), 56947388 (development cascade check), and 56952881 (original monolithic Boltz request, superseded by the completed split jobs). No held job was released or changed.

The four RF3 assessment jobs are 56959893, 56963246, 56964492 and 56983969. Their upstream jobs are 56959892, 56963245, 56964491 and 56983966, respectively. Each dependency references the whole corresponding job or array. No current project dependency had an impossible state.

Two earlier RFD3 CPU checks failed before sampling. The first compared the path of a Python decorator wrapper instead of the underlying reviewed function. The second expected a field absent from a historical execution record. Review 5 corrected these cases and passed in job 56983899. [First failure](rfd3-production-CPU-failure-56982969.json), [second failure](rfd3-production-CPU-failure-56983060.json), [successful validation audit](full49-msa-and-rfd3-review5-parent-audit.json).

## Completed draws and remaining work

**Optimized RFD3.** Job 56987688 completed in 6 minutes 19 seconds on an 80 GB A100. All four outputs matched their frozen identities, seeds and polymer lengths. All 28 listed output hashes, the four reservation receipts and the exact structure-derived sequence hashes matched. Every draw used 200 steps, one sample, BF16 mixed precision and the reviewed optimization once, with zero fallback calls. Peak reserved memory was 25.28 GB. The two joint structures had 41 and eight severe interchain clashes, respectively. The resource decision uses all four draws irrespective of geometry.

Parent approved the unchanged launcher and exact remaining chunk mapping after independently reviewing the pilot. IBEX accepted array **57008273** at 09:52:41 UTC with indices `1-11%1`, the same measured 80 GB A100 node `gpu108-16-r`, eight CPU cores, 64 GiB of host RAM and a 20-minute cap per task. Slurm reported `Priority` at the initial check. The 42 draws exclude the first four and the two originally registered draws. The staged release receipt SHA256 is `49af596bbf886060bc15fbd120c4ed6effb3f88e276faaf8ade15a6201049c5d`, and the unchanged launcher SHA256 is `5ec945a2c2a482459726c3baf7e2033fcc828784e45ac06948e524d8cec23b8b`.

**Supplementary dense RFD3.** Job 56987094 finished all nine draws in 10 minutes 4 seconds on an 80 GB A100. All 81 listed output hashes and all expected polymer lengths and structure-derived sequence hashes matched. Every draw used the original dense 200-step settings with one sample. Peak reserved memory was 38.36 GB. The nine structures had 25–81 interchain residue contacts and zero to ten severe interchain clashes. Together with the original Eco8 draw, all ten are accounted for. Preserve the ten outputs for the paired evaluation.

The current RF3 assessments can run after their prediction jobs finish. The 42-draw array was the only new submission. Full receipt and runtime verification is recorded alongside the retrieved artifacts in the workspace.

## Evidence identifiers

- UTC scheduler snapshot SHA256 `34f5514177704fa77346d64e9d5ebed7c7661ad0e74b12689a4d135a7a5df0f1`.
- Verified 13-draw audit SHA256 `919bce5fe033c756946f2f60c0ff62ceed53f25237b6161e640eb2d27a989b93`.
- Optimized pilot summary SHA256 `c864d6cd32259b1585f3dfbaba5d3e2ff7322cc39aa095935e0d1626e644c869`.
- Unchanged optimized chunk mapping SHA256 `c4f5d618ffcc07c58ef5b587ea84822e0c706b135bb80ec304d1c3b1ef9dc966`.

## 13:40 UTC scheduler refresh

The same five older jobs are recorded as cancelled before allocation. The active primary RFD3 array and all main RF3 jobs remain in Slurm; no newer failure or cancellation appears for their exact job IDs.

- Primary RFD3 array 57008273 has three successful production chunks and eight pending chunks. All 12 completed production draws still have valid receipts, giving 18 of 48 outputs after counting the four-draw pilot and two registered originals. Slurm displays `JobArrayTaskLimit` for chunks 4–11 and shows no dependency or estimated start. The requested node had all four GPUs allocated and about 41 GiB of scheduling memory unallocated, below the job's 64 GiB request. These are separate observations, and the displayed array reason alone does not establish the scheduler's internal cause.
- The 33 main RF3 predictions remain queued for priority, with no starts or job logs. Their four assessments still show normal `afterany` waits. Slurm estimated 19:21 UTC for the single prediction job 56959892 and gave no estimate for the three arrays. The ten supplementary RF3 predictions in array 57027950 also remain queued for priority.
- At 13:41 UTC accounting confirmed the two historical CPU-validation failures and their successful replacement again. Job 56982969 failed the decorated helper source check, and 56983060 failed on the missing legacy `implementation_sha256` field. The corrected job 56983899 completed at 05:19 UTC, and neither old job is a live dependency.
- The separate `yld-callers2` array 57007462 is genuinely blocked on `afterok:57007461` after its prerequisite exited 78. Those jobs are outside the retron workflow and were left untouched.

No submission, cancellation, release or dependency change was made. The exact UTC accounting, job configuration, output-summary checks and node snapshot are under `work/ibex-reconcile-latest`.

## 14:33 UTC read-only confirmation

The five historical job IDs still show cancellation at 09:41:45 UTC, with zero run time. Their replacement paths remain separate from the live benchmark. The older RFD3 validation failures and their successful replacement are unchanged.

The 33 primary and ten supplementary RF3 predictions are still queued for priority. Their five assessment jobs have live `afterany` dependencies. There are no prediction or assessment logs for those job IDs and no supplementary execution or attempt marker. The only impossible dependency observed belongs to the unrelated `yld-callers2` workflow.

Primary RFD3 remains at 18 valid outputs out of 48. The four completed chunk summaries match the earlier audited hashes and account for 16 draws, with two reused originals completing the count. The final eight chunks remain pending. All ten supplementary dense RFD3 outputs survive.

Keep the live arrays and assessment dependencies in place. The prepared eight-input supplementary increment still excludes all ten already queued predictions. If a relevant cancellation is later confirmed, check the exact affected task IDs for execution markers and output hashes before proposing any replacement. Retain completed and attempted results. An assessment of genuinely unstarted cases should record their absence and preserve the frozen denominator. The current evidence is under `work/ibex-reconcile-current`. No job or dependency was changed.
