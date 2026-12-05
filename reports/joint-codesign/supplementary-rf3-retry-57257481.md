# Supplementary RF3 retry on IBEX

IBEX accepted the original ten-case supplementary RF3 retry as array 57257481 on 5 December 2026 at 11:36:40 IBEX time. CPU assessment 57257482 is queued to run after every array task finishes. The first scheduler check showed the array waiting for priority and the assessment waiting for the array.

All ten tasks in the original array 57027950 exited in 1–2 seconds. Its frozen launcher ignored the supplied plan and source paths and checked the main array's source manifest against the supplementary checksum. Assessment 57029894 reported ten missing predictions. Its report and the old Slurm logs remain at their original paths. The ten case directories contained only their prepared inputs before the retry.

The retry uses the parameterized launcher and worker from the successful eight-case array 57033202. The original ten-case plan, prepared inputs and evaluator settings remain byte-identical. The original plan passed the retry dispatcher's read-only validation. The retry requests one 80 GiB A100, eight CPUs and 64 GiB of host memory per task, with one task running at a time and a 30-minute limit per task. The successful comparison array used 53–67 seconds per case.

The [retry assessment configuration](../../configs/hpc/rf3_supplementary45_retry_assessment_v1.active.json) matches the IBEX copy with SHA-256 `311ac53f365b983b1872aef977530196c73e32258bad7cc9585f4127afe4c6ad`. The assessment writes to `outputs/joint-rf3-supplementary45-retry-assessment-v1`. The earlier supplementary increment's assessment 57033350 verified all eight predictions, with one scaffold comparison and seven geometry-only results.
