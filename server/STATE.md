# STATE (append only)

2026-11-26T20:03:24Z main line: workspace created; stage 0 (build and smoke) starts.
2026-11-26T20:25:09Z round 001: pinned five bases in plan/models.json (sha256 212bfcaec3b3c4aa197ce97722154d82c769456a1467b8fdf781f7a3fc80c785); prepared pinned dataset splits/manifests (MuSiQue labeled dev split, HiddenBench 8 smoke + 57 held out), inference, speed, credit and PPO smoke entry points. CPU suite 7/7; A01 applied, Q03 pending.
2026-11-26T20:25:09Z round 001: Qwen CPU preflight passed (results/preflight/qwen35_9b.json, sha256 725837a2a46909d0e3e25aba4af18544d288fad879fe970fb7fde6bc31ad9fce); detached Qwen inference holds the lock from 20:23:41Z and chains Gemma inference after success. Gemma CPU preflight active. Next inspect launch exits, qualify/rerun seed and parsability/cut cells, then queue S-A/S-C/S-D slices within 8 GPU-h.
WAITING_GPU
2026-11-26T20:33:05Z round 002: Applied A02 to I1-tok and R1, including deterministic single-agent vote ties and 4*m R1 samples per problem. Qwen/MuSiQue provisional m=89 in plan/token_match/smoke/qwen35_9b/musique.json. CPU suite 8/8. Gemma-4-12B preflight passed (sha256 0a98e617323582f29354401bbe67b7ce722acbd5e114ed78d71f4a2e71a4f1e1).
2026-11-26T20:33:05Z round 002: Qwen I0 retained MuSiQue at 0.34 EM on 50 dev items. Initial MATH seed cut 37/50; fixed-budget cuts raised in Q04. Active Qwen inference chains Gemma inference, small-base vote and cap follow-ups, then Qwen S-A. Next inspect exit and qualification logs and advance remaining smoke cells.
WAITING_GPU
2026-11-26T20:55:08Z round 003: Applied A03 cap instruction, development qualification, and I0-think-long. Initial Qwen smoke exited 0. Gemma initial inference holds the lock; 50-item MuSiQue seed EM 0.52 with 4% cuts. Initial MATH seed EM 0.58 with 36% cuts awaits cap qualification.
2026-11-26T20:55:08Z round 003: Prepared A04/A06 T4 data and confinement scorer. APPS train/dev 1590/200 and introductory 1288/200. LiveCodeBench Lite v6 smoke/test 8/500 (data/livecodebench/manifest.json sha256 4cb6dea950bd430a070be4000ed1f20550b0aaaea410aff5946d8dcb6a7a09df). AIME26 smoke/test 8/22 and HMMT26 8/25. Break tests and T4 scorers passed on CPU.
2026-11-26T20:55:08Z round 003: Built shared rubric guidance, live board filtering, judge supervision, and smoke variant switches. A06 names U6p as selectable and U6r as reference. A05 substitution and removal share the keep branch, with a 32-post fork-noise check, exact prompt grouping, role ablation, R7 and R8. Verified 31 CPU tests (logs/cpu_tests_round003_complete.log sha256 dd86cc7d403efd1c33d52adf70c5aca5c923e743d8dc32233c0e10b8402e69d6). GPU behavior is pending.
2026-11-26T20:55:08Z round 003: Detached chain continues through both small-base qualified inference and speed slices, self-judge S-C, and Qwen R1. Next inspect exits and locked GPU time, then extend remaining S-C, S-D and large-base smoke. Pilot measurements and reports are pending.
WAITING_GPU
2026-11-26T21:13:30Z round 004: Gemma-4-12B initial inference exited 0. The two completed initial holds used 30m11s. Qwen3.5-9B qualified inference has the detached GPU ticket and Qwen3.8 CPU preflight is active.
2026-11-26T21:13:30Z round 004: Applied A07 to the two-level advantage, aggregator training, one-pass PPO, judge loss weight, 1% training credit sample, keep-sample reuse, and unscored agent boards. I0-share and the comparison sets are in code and plan/task_comparisons.md. Added fan-out selection, 1K decode and BF16 device probes to S-A.
2026-11-26T21:13:30Z round 004: CPU suite 31/31 (logs/cpu_tests_round004_A07.log sha256 0ffe52b056cb4f5b21a42921d74b4da90f28b687dee68fdf061c06cfc18a2722). Additional CPU checks covered PPO averaging, fan-out selection and priming, the timeout exit, and the one-call judge probe.
2026-11-26T21:13:30Z round 004: A08 holds rubric alternatives, OURS smoke, and dependent pilot work. The detached chain runs qualified inference and speed, substitution/removal and A/A with one local parse probe, process cleanup, and R1 through R8. Next check GPU exits and budget, then write the smoke report with A08 holds and advance the independent pilot rows.
WAITING_GPU
2026-11-26T21:34:28Z round 005: Implemented A09/A10 through the fixed judge, credit fit, retained-board probabilities, stopping and training switches on CPU. A11 holds this method and its GPU jobs. The detached chain runs independent smoke only.
2026-11-26T21:34:28Z round 005: Added arbitrary same-round subset continuations with shared prior-board prompts batched together. CPU suite passed 35/35 (logs/cpu_tests_round005_final.log sha256 3eb9a808d7cfcae1293230f2dea99c66f5ce1a6431dcb6e9a1c1f1534a9a34e1). A separate CPU check passed for the E4 judge and continuation batch.
2026-11-26T21:34:28Z round 005: Qwen3.8 CPU preflight passed. Gemma-4-26B preflight rejected a vision projection matched by LoRA. Restricted Gemma-4-26B LoRA to the language tower, checked the 205 text targets against the pinned checkpoint index, and relaunched CPU preflight.
2026-11-26T21:34:28Z round 005: Qwen3.5-9B qualified inference has held the GPU lock since 21:22:21Z. Initial SMOKE_REPORT.md and results/report_data.json include completed checks and A11 holds. P-1 and engine-only P-2 entry points are prepared, with pilot launches pending completion of independent smoke.
WAITING_GPU
2026-11-26T21:40:45Z round 006: Applied A12 and rebuilt SMOKE_REPORT.md and results/report_data.json. Qwen MuSiQue I0-think and I0-think-long are INFO with their original parse and cut shares.
2026-11-26T21:40:45Z round 006: Qwen MuSiQue I4 cut 3/16 intermediate turns at 2,048 tokens. The next qualification replay can try 4,096. CPU swarm tests passed 16/16 (logs/cpu_tests_round006.log sha256 3af5be743eca5e07927285d157bda2f1e4cef92bba5125da579a33a1bd3331f9), including the A11 subset checks. The cap escalation passed a separate CPU check.
2026-11-26T21:40:45Z round 006: Gemma-4-26B CPU preflight passed (results/preflight/gemma4_26b.json sha256 a590da57516cc962e27d98487ecb81dacde572ebab8277986951b6531312b597). Started Gemma-4-31B CPU preflight with LoRA restricted to its language tower. The detached Qwen qualified smoke has reached MATH and still holds the GPU lock.
WAITING_GPU
2026-11-26T21:44:51Z round 007: Fixed and CPU-verified smoke report evidence selection. S-F cites a passing sandbox and broker suite, and S-D includes the CPU preflight artifact with each completed training row. Report regeneration awaits completed new cells.
2026-11-26T21:44:51Z round 007: Qwen qualified smoke continues under the lock. The 4,096-token MATH seed trial cut 11/50, and the 8,192-token trial is running. Gemma-4-31B CPU preflight is active.
WAITING_GPU
2026-11-26T21:58:32Z round 008: Applied A13. Prepared the detached P-4/P-5 pilot links, learning-rate selection, baseline cost breakdown, and pilot report generator. Q11 asks how to derive the 800-episode R2 allowance from P-5 while the 48-episode cost pilot remains unchanged.
2026-11-26T21:58:32Z round 008: Prepared resumable stage 2B untrained evaluation and I1-tok out-of-reach freezing. The 35-test CPU suite and targeted baseline checks passed (logs/cpu_tests_round008.log and logs/baseline_cpu_round008.log). Pilot GPU validation and the equal-time stage 2B training driver are pending.
2026-11-26T21:58:32Z round 008: Refreshed SMOKE_REPORT.md and results/report_data.json with Qwen MATH. At an 8,192-token cap, the seed trial scored 0.86 EM and cut 7/50 readouts. The I5 trial cut 54/96 posts at the A03 fallback of 512. The Qwen follow-up still holds the GPU; Gemma-4-31B CPU preflight remains active.
WAITING_GPU
2026-11-26T22:18:39Z round 009: Qwen follow-up exited 124 during MATH voting. After A14/A15, stopped the superseded retries, verified GPU cleanup and relaunched the independent follow-up with a 6,600-second timeout. It holds the lock and is running HiddenBench; the chain next advances to Gemma-4-12B.
2026-11-26T22:18:39Z round 009: A14 time projection now uses R2 generation and auxiliary seconds plus 25 mean update costs. Added resumable stage 2B training with 32-episode updates, adapter and optimizer checkpoints, and actual elapsed GPU time at each evaluation. CPU resume and projection checks passed; GPU dispatch and validation remain pending.
2026-11-26T22:18:39Z round 009: A15 data prepared from pinned files. ArXivMath has 2,405 train, 200 development, 370 monthly test rows, and zero train rows overlapping monthly test sources. SmallMath has 600 test rows. Row licences are saved in data/arxivmath_training/manifest.json (sha256 2844fc843847722da08b5bf5cba05fb3016a8e10747a7d2ccbd492dfe47e2693); model release dates are in plan/models.json.
2026-11-26T22:18:39Z round 009: Q12 holds T2 scoring. The pinned MathArena parser sends model-derived text to SymPy's eval-based string conversion. No such call was run. T2 preparation is independent, and ordinary smoke and pilot paths continue without T2 until the ruling.
2026-11-26T22:18:39Z round 009: Gemma-4-31B CPU preflight passed (sha256 52ef0226994ec446d77e0c2344014331fc7541e9f86e7ce9d338239e720728f2). CPU suite passed 35/35. SMOKE_REPORT.md and results/report_data.json include the new inference results and the T2 hold; MuSiQue I4 still cut 1/16 turns at 4,096.
WAITING_GPU
2026-11-26T22:34:46Z round 010: Refreshed SMOKE_REPORT.md and results/report_data.json with completed Qwen HiddenBench and APPS rows. APPS I0 scored 0/8 and cut 1/8; HiddenBench inherited its T1 caps and its failed rows remain visible.
2026-11-26T22:34:46Z round 010: The detached Qwen follow-up holds the GPU lock and is on APPS. The chain advances to Gemma-4-12B, then retries Qwen MuSiQue I4 at a 6,144-token turn cap before S-A. The prior cap cut 1/16 turns. The retry passed a CPU check and awaits GPU validation.
2026-11-26T22:34:46Z round 010: Added the smoke-to-pilot handoff and the independent pilot report link. The pilot report records the Q12 hold on T2. Shell syntax and report rendering passed, and the swarm CPU suite passed 16/16 (logs/cpu_tests_round010_swarm.log sha256 62addcfbb48fe919c7c9e26859d609d1ad890cf427a00356eba38370cd05a3da).
WAITING_GPU
2026-11-26T23:02:37Z round 011: Qwen follow-up exited 1 when an APPS I3 prompt (11,581 tokens) plus its 8,192-token readout cap exceeded the 16K context. Resumed the detached chain under the GPU lock with a 40,960-token coding context. The engine accepted the larger window, and the failed row awaits completion.
2026-11-26T23:02:37Z round 011: Preserved completed smoke rows and refreshed SMOKE_REPORT.md and results/report_data.json. Applied the coding context to the downstream pilot and baseline paths. All 16 swarm CPU tests and the task context check passed. Q12 still holds T2 scoring.
WAITING_GPU
2026-11-26T23:47:16Z round 012: Implemented A16 with the pinned MathArena parser and equivalence checker confined to the T4 runner. CPU suite passed 38/38, including ten unequal comparisons, and the expanded checker probes passed. The detached gold check is active. Its launch predates the addition of the 16 reserved hard-math smoke rows, which the verifier will append on its next invocation. T2 scoring still requires the completed gold check.
2026-11-26T23:47:16Z round 012: Fixed concurrent sandbox startup and isolated the MathArena UID. Rescored the eight saved Qwen LiveCodeBench I0-think responses after the initial checker run overlapped their scoring. The row changed from 2/8 to 5/8 (logs/cpu_livecodebench_rescore_round012.log). Refreshed SMOKE_REPORT.md and results/report_data.json. The Qwen follow-up still holds the GPU and chains Gemma.
WAITING_GPU
2026-11-27T00:02:15Z round 013: Completed the A16 gold check, including reserved smoke rows. 30 of 3,638 failed (28 October ArXivMath, one August, one training timeout). The full ID list is in Q13 and results/runner/t2/gold_check.json (sha256 fcd6357730b089edf6fc4c6ebb102f775c3a26c6fdad220d2c1ebe3f5ea6f187). T2 scoring remains held.
2026-11-27T00:02:15Z round 013: Prepared the resumable A13 stage 2B launcher and paired-bootstrap report, with the seed-0 budget and vote-miss freeze in the dispatch order. Stage 2B dispatch awaits the pilot outputs.
2026-11-27T00:02:15Z round 013: Implemented A17 balanced-board collection, likelihood scoring, timing sweeps, nested variance estimates and the report. Its detached chain is wired after independent pilot finalization. CPU suite passed 38/38, and all 16 swarm tests passed after the prompt refactor. Synthetic A13/A17 checks passed (logs/cpu_pipeline_round013.log sha256 6a614b151de88b95b0672f50df96f6462502bcd0589119a919b666270739be22). GPU validation is pending.
2026-11-27T00:02:15Z round 013: Refreshed SMOKE_REPORT.md and results/report_data.json with the A16 gate and new Qwen LiveCodeBench rows. Qwen smoke still holds the GPU lock and chains Gemma on completion.
WAITING_GPU
2026-11-27T01:37:54Z round 014: A18 kept MathArena at d98156fa67822629b7554faabeeea5682f4ad0ca after checking upstream. Froze plan/matharena_gold_exclusions.json (sha256 d023b0f2bbd65f76caf3dae1b3502b16c07d45fd842fb24bada10bd9a487bb84). Gold exclusions are train 1/2405, dev 0/200, test 29/1017 (August 1/57 and October 28/47), and hard-math smoke 0/16. October exceeds 10% and is omitted in full from scoring and pools.
2026-11-27T01:37:54Z round 014: Released T2 scoring for retained rows and verified filtering, direct scoring, pooled reporting, and 18 CPU tests. Updated SMOKE_REPORT.md and results/report_data.json. Gemma-4-12B follow-up still holds the GPU and chains Qwen I4 retry, then T2 smoke.
WAITING_GPU
2026-11-27T01:55:04Z round 015: Implemented A19 full-factorial boards, a keep-all chain and earlier-round likelihood toggles, with task-bootstrap reporting and a 4.5 GPU-h cap shared across pending T1/T2 cells. CPU swarm tests passed 16/16 and the synthetic collection, allocation and report checks passed (logs/cpu_varcomp_round015.log sha256 36c0aadd0930c7edd608b3feb875d944b744db8708096317e8c8156f65a65bf2). GPU validation follows the independent pilot.
2026-11-27T01:55:04Z round 015: Gemma-4-12B follow-up exited 0. The Qwen MuSiQue I4 retry parsed every answer and cut no calls at the 6,144-token turn cap. Refreshed SMOKE_REPORT.md and results/report_data.json. Qwen MathArena smoke now holds the lock and chains the remaining independent smoke.
WAITING_GPU
2026-11-27T02:57:34Z round 016: Qwen speed smoke failed when vLLM rejected the constants callback. Replaced it with a named worker method, verified the constants artifact on GPU, and resumed the detached job from the saved E0/E1 repeats. The 16 swarm CPU tests passed (logs/cpu_tests_round016_swarm.log sha256 6a952264e75772631aede45dc43c494455a0be9eb8323135da0f266aa7767d20).
2026-11-27T02:57:34Z round 016: Held Qwen ArXivMath I2 under A16 after 4/16 checker timeouts and recorded Q14. Updated SMOKE_REPORT.md and results/report_data.json. The chain continues independent smoke and will resume the reserved Qwen AIME26 and HMMT26 checks from saved caps.
WAITING_GPU
2026-11-27T05:56:26Z round 017: Both small-base S-A and contribution/A/A runs finished. Fixed the U1 JSON score wrapper and replayed Gemma’s saved judge response on CPU. All 16 swarm CPU tests passed. Updated SMOKE_REPORT.md and results/report_data.json.
2026-11-27T05:56:26Z round 017: Forced crash and timeout cleanup passed, and Qwen R1 training smoke reacquired the lock. Completed smoke holds total 8.90 of 10 GPU-h. Q15 asks how to handle unrun smoke cells at the cap. Q14 remains open.
WAITING_GPU
2026-11-27T06:49:43Z round 018: Qwen R1 training smoke timed out after saving both rollout batches and the first of two updates. Marked the cell FAIL and added its measured rates and peak memory to SMOKE_REPORT.md and results/report_data.json. All 16 swarm CPU tests passed (logs/cpu_tests_round018_swarm.log).
2026-11-27T06:49:43Z round 018: Completed smoke holds used 9.73 of 10 GPU-h. Qwen R2 is under the GPU lock with a 938-second timeout drawn from the remaining allowance. Q14 and Q15 remain open.
WAITING_GPU
2026-11-27T07:05:53Z round 019: Qwen R2 / Avalon-M1 passed 16 rollout episodes, two finite updates and the reloaded adapter evaluation. R3 timed out with eight rollout episodes and one update saved. The GPU had no orphaned workspace processes after R3.
2026-11-27T07:05:53Z round 019: Smoke used 35,976 lock seconds of 36,000 with zero launchable seconds after cleanup and timestamp reserves. Marked 242 unrun cells budget-limited pending Q15. Updated SMOKE_REPORT.md (sha256 d37e90fda2fdfdfb46946b537d7c196d327602c80cf90628c419e1f60a99e4ba) and results/report_data.json.
2026-11-27T07:05:53Z round 019: Detached Qwen P-1 started under the GPU lock at 07:05:26Z. Kept the Q14 hold on Qwen ArXivMath I2 development qualification while advancing the independent pilot rows. All 16 swarm CPU tests and the Q14 scoping check passed.
WAITING_GPU
2026-11-27T09:08:39Z round 020: Qwen P-1 timed out during MuSiQue I3 cap qualification after saving 11 development rows and their completed cap trials. The detached continuation acquired the GPU lock at 09:07:16Z and reuses those outputs. The chain now resumes on timeouts that saved new results and skips finished tasks.
2026-11-27T09:08:39Z round 020: Refreshed PILOT_REPORT.md (sha256 2410144eddf6f715cfb976308dc0e9f5a9786a4e5b718f6a891447517d89ab50) and results/report_data.json. MuSiQue I0 scored 39.5% EM with no cuts on 200 items. All 16 swarm CPU tests and the simulated P-1 interruption/resume check passed. Q14 and Q15 remain open.
WAITING_GPU
2026-11-27T09:47:06Z round 021: Qwen P-1 part 2 exited 1 on MuSiQue I3 because a 14,910-token prompt plus its 2,048-token completion cap exceeded the 16,384-token window. Raised the T1 engine window to 40,960 and verified all five pinned context limits and all 16 swarm CPU tests.
2026-11-27T09:47:06Z round 021: Detached Qwen P-1 part 3 acquired the GPU lock at 09:46:30Z and reuses saved rows, including MuSiQue I2 at 17.8% development EM. The pilot report already includes I2. Q14 and Q15 remain open.
WAITING_GPU
2026-11-27T12:53:52Z round 022: Qwen P-1 part 3 timed out after completing MuSiQue qualification and saving ArXivMath cap trials. Detached part 4 has held the GPU lock since 11:46:29Z and is continuing the ArXivMath I5 cap ladder.
2026-11-27T12:53:52Z round 022: Updated PILOT_REPORT.md (sha256 96e67895c053f0f5aa10725e180e89eb3dcab3112f8ffe669af76711d4fdcd65) and results/report_data.json. Qwen ArXivMath I0 scored 16.5% EM on 200 items, with 44.5% cut at the registered 8,192 ceiling and zero checker timeouts, crashes or kills.
2026-11-27T12:53:52Z round 022: MuSiQue used placement (a), U=128 and 103 vote samples. I3 and I4 turn-cut shares were 10.7% and 6.0%; added development retries at 4,096 and 6,144 before the engine ladder, which now uses the 40,960-token T1 context. All 16 swarm CPU tests and the simulated cap retry passed. Q14 and Q15 remain open.
WAITING_GPU
2026-11-27T16:01:24Z round 023: Qwen ArXivMath I5 scored 21.0% EM on 200 development problems. At the 2,048-token post ceiling, 65.4% of posts and 0.5% of readouts were cut. The checker recorded zero timeouts, crashes or kills. Updated PILOT_REPORT.md (sha256 6970ca1dae69bb4c0407b0ef0e478215615c200e947acb31e68ddd183bf97807) and results/report_data.json.
2026-11-27T16:01:24Z round 023: Qwen P-1 part 5 timed out while scoring I0-think. Added problem-batch checkpoints for the long T2 P-1 rows, with the A16 limit applied to each complete row. All 16 swarm CPU tests and a simulated interruption, resume and A16 hold passed (logs/cpu_tests_round023_swarm.log and logs/cpu_tests_round023_p1_resume.log).
2026-11-27T16:01:24Z round 023: Detached Qwen P-1 part 6 has held the GPU lock since 15:46:15Z and is regenerating the interrupted row. The checkpoint change takes effect on the next invocation. Q14 and Q15 remain open.
WAITING_GPU
2026-11-27T17:49:15Z round 024: Applied A20 and refreshed SMOKE_REPORT.md and PILOT_REPORT.md. Released the Qwen ArXivMath I2 smoke hold, preserved its 4/16 timeout count, and recovered all four strings plus one prior cap-trial timeout. All 16 CPU swarm tests and the A20/A21/A22 checks passed.
2026-11-27T17:49:15Z round 024: Wired A21 just-in-time smoke under its separate 6 GPU-h cap. A22 CPU width results cover four saved MuSiQue rows, with no eligible T2 row. The small-base decode job took the lock at 17:46:07Z and has saved timing repeats. Qwen P-1 part 7 is queued behind it after part 6 timed out.
WAITING_GPU
2026-11-27T18:17:45Z round 025: A22 small-base width used 1,691 of 1,800 lock seconds. Both E4 grids completed, with 10× decode speedup first reached at width 16 for both prefix lengths. E1 timed out with 2 Qwen and 6 Gemma cells incomplete. WIDTH_REPORT.md (sha256 da740f459bb0c32988cb76b9add089da35bb0c0b5f4ab00864c21c1303adcc53) and results/report_data.json record the exits and retain three-repeat summaries.
2026-11-27T18:17:45Z round 025: Verified the width report and all 16 swarm CPU tests. Qwen P-1 part 7 has held the lock since 18:14:19Z and resumes the ArXivMath rows with saved problem-batch checkpoints.
WAITING_GPU
2026-11-27T21:21:34Z round 026: Qwen ArXivMath I1 completed 200 development problems at 23.0% EM, with 45.7% of sample responses cut and one checker timeout in 200 scored votes. Updated and verified PILOT_REPORT.md and results/report_data.json.
2026-11-27T21:21:34Z round 026: Part 7 timed out and chained part 8, which holds the GPU lock since 20:14:14Z. The token-matched vote is running with the frozen m=4.
WAITING_GPU
2026-11-28T00:25:24Z round 027: Qwen ArXivMath development I1-tok (m=4) scored 21.0% EM on 200 problems, with 45.9% sample cuts and 2/800 checker timeouts. I5-nc scored 19.5% EM, with 83.4% post cuts and 1/200 checker timeouts. Verified PILOT_REPORT.md (sha256 904d7193cf2f161df312c3152e41c613f0587963dcf4e9e1b4c069686511d08d) and results/report_data.json against the saved results.
2026-11-28T00:25:24Z round 027: P-1 part 9 timed out during an I2 cap trial. Reused the P-1 math batch checkpoints for new T2 baseline cap trials and verified resume and A20 timeout grouping on CPU plus 16 swarm tests. Part 10 holds the lock since 00:13:42Z and continues with the code it loaded before the change.
WAITING_GPU
2026-11-28T01:45:31Z round 028: Built A23/A26/A27 I6 protocol, attention reference, offline critic, and training dispatch at width 16 with Qwen T1 widths 4 and 8. Width 2 is ineligible for four T1 shares. All 38 CPU tests and targeted slot, replay, attention, and report checks passed. The existing I6 ticket maps to B=16 and waits behind pilot part 10. GPU measurements are pending.
2026-11-28T01:45:31Z round 028: A24 keeps Qwen ArXivMath I2 held (4 of 8 failures in the three largest problem counts). PILOT_REPORT.md and Q17–Q18 are updated. T5 split 300/100/430 and the Appendix F judge template are pinned. Rebuilding the 100,195-document BM25 index with positional postings after slow recall queries. T5 recall is pending, and raw text stays under data/browsecomp_plus.
WAITING_GPU
2026-11-28T01:54:52Z round 029: Enabled token timestamps for the BrowseComp-Plus width probe. The targeted CPU check and all 16 swarm tests passed. The positional BM25 index is still rebuilding and development recall is pending.
2026-11-28T01:54:52Z round 029: Verified PILOT_REPORT.md and results/report_data.json include the new Qwen ArXivMath I3 cap-trial timeout. P-1 part 10 still holds the GPU, with the I6 B=16 smoke ticket queued behind it.
WAITING_GPU
2026-11-28T02:39:32Z round 030: Qwen MuSiQue B=16 scored 22% EM on 50 items (single-agent reference 44%). The first job timed out after two repeats; the final repeat and decode-width probe are queued behind B=4. All 3,104 checks hit the cache, with 247 reusing sampled tokens. Q19 asks which hit criterion gates T5.
2026-11-28T02:39:32Z round 030: Refreshed PILOT_REPORT.md and results/report_data.json. Qwen ArXivMath I3 at 1,024 turn tokens had zero checker failures in 200 answers. Pilot part 11 is staged behind the I6 chain. T5 has indexed 100,195 documents and development recall is still running.
WAITING_GPU
2026-11-28T03:05:17Z round 031: Qwen MuSiQue widths 4 and 16 completed three repeats and decode probes. EM was 20% and 22%, and median reference-to-swarm time ratios were 0.149 and 0.108. The width-4 GPU command exited 0 before a wrapper syntax error; the current wrapper passed bash -n. Refreshed and verified SMOKE_V2_REPORT.md and results/report_data.json.
2026-11-28T03:05:17Z round 031: Cached per-term FTS5 BM25 scores for T5 and verified ranking and tie parity in 32 fixture and four corpus comparisons. All 16 swarm CPU tests passed. A detached recall pass is active. Width 8 holds the GPU lock, with T1 training and pilot part 11 staged. Q19 is open.
WAITING_GPU
2026-11-28T03:15:00Z round 032: BrowseComp-Plus query-text BM25 recall on 100 local development items was 4.48% at 5 and 12.31% at 100 for evidence documents, and 5.70% and 15.02% for gold documents. Verified the IDs, means, and input hashes and updated SMOKE_V2_REPORT.md (sha256 c32bbb8b612f075eaf4d8ac164cb002f767bfcea2d56b6e7c96868bad193f91c) and results/report_data.json.
2026-11-28T03:15:00Z round 032: Qwen MuSiQue width 8 holds the GPU lock with two of three repeats saved. T1 training and P-1 part 11 remain staged. Q19 is open.
WAITING_GPU
2026-11-28T03:28:25Z round 033: Qwen MuSiQue B=8 exited 0 after three repeats and the decode probe. On 50 items, EM was 16% (one-agent reference 46%); median swarm throughput was 190.3 tok/s and reference-to-swarm time ratio 0.112. Verified SMOKE_V2_REPORT.md (sha256 8c399fd231078d1810febdb8ee042bbf4609773915046d3ed4bb7aa2d50d204e) and results/report_data.json against the saved inputs.
2026-11-28T03:28:25Z round 033: T1 training link 1 holds the GPU lock since 03:20:50Z; the 32-task rollout is saved and update 1 is running. P-1 part 11 remains staged. T5 CPU recall exited 0; Q19 is open.
WAITING_GPU
2026-11-28T04:08:55Z round 034: Qwen T1 S5 saved both finite 32-task updates; the reloaded adapter scored 3/16 EM (0.2896 F1). Mean absolute log-probability deltas were 0.01888 and 0.01922, with maxima 1.367 and 1.586. Q20 asks about a targeted replay check.
2026-11-28T04:08:55Z round 034: Qwen M7 merge throughput was 203.1 tok/s without speculation and 141.3 with it across three repeats; 54/150 paired outputs matched exactly. Shared-prefix attention matched 160/160 FP32 and 157/160 BF16 next-token argmaxes, with maximum logit deltas of 3.576e-5 and 0.25.
2026-11-28T04:08:55Z round 034: Verified SMOKE_V2_REPORT.md (sha256 e902b9d056ac9f9ede6acbf95bf1c463a00aca8b820da136b99c1dac5cfd3266), all recorded input and script hashes, and 16 CPU tests. The Gemma-4-12B FP32 attention job has held the GPU lock since 04:08:16Z. P-1 part 11 remains staged and Q19 is open.
WAITING_GPU
2026-11-28T04:59:49Z round 035: Qwen AIME26 B=16 exited 0 with three timing repeats. I6 and the one-agent reference both scored 5/8 EM. Median reference-to-swarm time ratio was 0.4795, and there were zero checker failures in 16 scored answers.
2026-11-28T04:59:49Z round 035: Gemma-4-12B attention matched 160/160 FP32 and 158/160 BF16 next-token argmaxes. Maximum logit differences were 0.001295 and 5.25. Updated SMOKE_V2_REPORT.md (sha256 76dc6eac46ab56ccea9ef770c505d56deb34a1fbd66f4c96378a4cdfe173b30a) and results/report_data.json.
2026-11-28T04:59:49Z round 035: Cached compact pilot episode fields across report widths. Verified identical report text and figures, 124 input hashes, nine script hashes, and all 16 swarm CPU tests.
2026-11-28T04:59:49Z round 035: Qwen HMMT26 B=16 holds the GPU lock since 04:58:20Z. P-1 part 11 remains staged behind the smoke chain. Q19 and Q20 remain open.
WAITING_GPU
2026-11-28T05:40:15Z round 036: Qwen HMMT26 B=16 exited 0 after three timing repeats. I6 and the one-agent reference each scored 6/8 EM; the median reference-to-swarm time ratio was 0.4206, with zero checker failures in 16 scored answers.
2026-11-28T05:40:15Z round 036: Verified SMOKE_V2_REPORT.md (sha256 9065a27e22957d7de473d7cb86be829ca157acf53bbeee8e83c1557baa841e58) and all 129 input and nine script hashes in results/report_data.json. Amendment 07 used 3.319 of 11 GPU-h. Qwen ArXivMath B=16 holds the lock since 05:39:27Z. P-1 part 11 remains staged; Q19 and Q20 remain open.
WAITING_GPU
2026-11-28T07:14:39Z round 037: Qwen ArXivMath B=16 exited 0 after three timing repeats. I6 and the one-agent reference each scored 2/30 EM, with zero failures across 60 checker calls. The median reference-to-swarm time ratio was 0.2414 (range 0.2228–0.2939).
2026-11-28T07:14:39Z round 037: Verified SMOKE_V2_REPORT.md (sha256 034cd99be2a3215217225bf0930484726578fffbba6cb4b61f3cf8c1da28d7b9) and all 138 input and nine script hashes. Amendment 07 used 4.859 of 11 GPU-h. T2 training link 1 holds the lock since 07:14:05Z; P-1 part 11 remains staged and Q19–Q20 remain open.
WAITING_GPU
2026-11-28T07:57:11Z round 038: Qwen LiveCodeBench B=16 exited 0 after three timing repeats. I6 passed 3/8 tasks and the one-agent reference passed 4/8. The median reference-to-swarm time ratio was 0.9287 (range 0.3443–1.5454).
2026-11-28T07:57:11Z round 038: T2 S5 update 1 exited 1 with a CUDA OOM after saving its 16-task rollout. Enabled gradient checkpointing in the zero-dropout Qwen update and staged a retry from the saved rollout after T4, before Qwen reference timing. GPU recovery is pending.
2026-11-28T07:57:11Z round 038: All 16 swarm CPU tests, exact toy Qwen log-probability and gradient parity, and four detached retry fixtures passed. Verified SMOKE_V2_REPORT.md (sha256 50c4c7ec25421376eb543b87b248b1aa9ecc2af76c66fb0c3dbedd8afca5ff6b) and all 145 input and nine script hashes. Amendment 07 used 5.492 of 11 GPU-h.
2026-11-28T07:57:11Z round 038: Qwen T4 training link 1 holds the GPU lock since 07:54:07Z. P-1 part 11 remains staged. Q19 and Q20 remain open.
WAITING_GPU
2026-11-28T09:14:24Z round 039: Qwen T2 resumed from the saved rollout and completed both finite S5 updates. Reloaded T2 and T4 adapters scored 1/16 and 2/16 EM. T4 update 1 completed under the lock before its wrapper reported a syntax error. All four T2/T4 log-probability maxima were on forced card-closing tokens. Fixed replay and verified all saved forced positions and 16 CPU tests. GPU replay and reruns are covered by Q21.
2026-11-28T09:14:24Z round 039: Verified SMOKE_V2_REPORT.md (sha256 9157f81f371bf7dd34a7e1a89026069e9f9e5c2e2b7e14211db8f33d669fd15d) and all 199 input and nine script hashes. Completed Amendment 07 holds total 6.703 of 11 GPU-h. Qwen reference width timing holds the GPU lock since 09:08:00Z. P-1 part 11 remains staged, and Q19–Q21 remain open.
WAITING_GPU
2026-11-28T09:26:11Z round 040: Qwen reference timing exited 0. At width 32 with an 8,000-token prefix, shared-prefix attention took 65.2 ms per decode step and stock took 117.2 ms (three-repeat medians). Shared completed all width-64 repeats. Stock completed one repeat before a GPU OOM.
2026-11-28T09:26:11Z round 040: Verified SMOKE_V2_REPORT.md (sha256 fa2ce11de45b0e854eb5428594a518acfd2df0b2220622a9ea65d7f6864407e4), all 244 input and nine script hashes, and 16 swarm CPU tests. Amendment 07 used 6.916 of 11 GPU-h in completed holds. Gemma MuSiQue holds the lock since 09:22:57Z. P-1 part 11 remains staged and Q19–Q21 remain open.
WAITING_GPU
2026-11-28T09:50:12Z round 041: Gemma-4-12B MuSiQue B=16 completed three repeats. I6 scored 18/50 EM and the one-agent reference scored 27/50. Median reference-to-swarm time ratio was 0.2146 (range 0.2095–0.2411).
2026-11-28T09:50:12Z round 041: Verified SMOKE_V2_REPORT.md (sha256 c4336f1d00614070ca7b844daf7250f806a31334e99e314021bdb6bd016c2114), all 250 input and nine script hashes, and 16 swarm CPU tests. Amendment 07 used 7.322 of 11 GPU-h in completed holds. Gemma AIME26 holds the lock since 09:49:34Z. P-1 part 11 remains staged. Q19–Q21 remain open.
WAITING_GPU
2026-11-28T10:34:43Z round 042: Gemma-4-12B AIME26 B=16 exited 0 with three timing repeats. I6 scored 3/8 EM with 5/8 parsable final answers; the one-agent reference scored 6/8 EM. The median reference-to-swarm time ratio was 0.4215 (range 0.3547–0.4534). There were zero checker failures in 16 scored answers.
2026-11-28T10:34:43Z round 042: Verified SMOKE_V2_REPORT.md (sha256 88902fa6762044ee6d9bf8b7b370ec9f71ff4f8c94493f35bac6b5e8f67609c5), all 256 input and nine script hashes, and 16 swarm CPU tests. Amendment 07 used 8.006 of 11 GPU-h in completed holds. Gemma HMMT26 has held the lock since 10:34:10Z. P-1 part 11 remains staged; Q19–Q21 remain open.
WAITING_GPU
2026-11-28T11:14:18Z round 043: Gemma-4-12B HMMT26 B=16 exited 0 after three timing repeats. I6 scored 4/8 EM with 8/8 parsable answers; the one-agent reference scored 6/8 EM. Median reference-to-swarm wall-time ratio was 0.4383 (range 0.3899–0.4914), with zero checker failures in 16 answers.
2026-11-28T11:14:18Z round 043: Verified SMOKE_V2_REPORT.md (sha256 f1b272066a222ff89ce05393a3904f526e754e50c51bd250694e2d4661439d53), all 261 input and nine script hashes, and all 16 swarm CPU tests. Amendment 07 used 8.623 of 11 GPU-h in completed holds.
2026-11-28T11:14:18Z round 043: Started the scheduled Gemma ArXivMath link while the HMMT26 report rendered. ArXivMath has held the lock since 11:13:21Z. P-1 part 11 remains staged; Q19–Q21 remain open.
WAITING_GPU
2026-11-28T12:10:56Z round 044: Gemma-4-12B ArXivMath B=16 exited 0 after three repeats. I6 and the one-agent reference each scored 5/30 EM and parsed 29/30 answers. Every plan had one part. Median reference-to-swarm wall-time ratio was 0.2571 (range 0.1653–0.2576), with zero failures in 60 checker calls.
2026-11-28T12:10:56Z round 044: Verified SMOKE_V2_REPORT.md (sha256 b2dfbb385781d8308867ce67b19c43c5144befcd201ed7b2c3b16464f4ebd296), 266 input hashes, nine script hashes, and all 16 swarm CPU tests. Amendment 07 used 9.533 of 11 GPU-h in completed holds.
2026-11-28T12:10:56Z round 044: The detached controller started Gemma-4-12B LiveCodeBench, which holds the GPU lock since 12:09:54Z. P-1 part 11 remains staged and Q19–Q21 remain open.
WAITING_GPU
2026-11-28T12:29:16Z round 045: Gemma-4-12B LiveCodeBench B=16 exited 0 after three timing repeats. I6 and the one-agent reference each passed 7/8 tasks. All 24 plans fell back to one part. In repeat 0, 28/128 cards parsed and 100/128 part responses hit the cap. Median reference-to-swarm wall-time ratio was 0.1735 (range 0.1264–0.1925).
2026-11-28T12:29:16Z round 045: Verified SMOKE_V2_REPORT.md (sha256 e7844ccc7cae4d2dcb4e86b88476e1c89e3edde47bb46f8ea0b9477c1138a651), all 272 input and nine script hashes, and all 16 swarm CPU tests. Amendment 07 used 9.813 of 11 GPU-h in completed holds.
2026-11-28T12:29:16Z round 045: Detached Gemma reference width timing holds the GPU lock since 12:28:27Z. P-1 part 11 remains staged and Q19–Q21 remain open.
WAITING_GPU
2026-11-28T12:57:19Z round 046: Gemma-4-12B reference timing exited 0. With an 8,000-token prefix at width 32, three-repeat median decode steps took 134.7 ms with shared-prefix attention and 404.6 ms with stock attention. Shared completed all width-64 repeats and stock ran out of GPU memory on its first repeat.
2026-11-28T12:57:19Z round 046: Verified SMOKE_V2_REPORT.md (sha256 86b0396b7c51107604d7c4d253472febb991a1f7849fe9021f3f1ad2ddfca6fe), all 355 input and nine script hashes, and all 16 swarm CPU tests. Amendment 07 completed holds used 10.263 of 11 GPU-h. The detached chain started Qwen BrowseComp-Plus collection under the lock at 12:56:14Z using the existing S2 prefix-hit gate. P-1 part 11 remains staged and Q19–Q21 remain open.
WAITING_GPU
2026-11-28T15:00:44Z round 047. Applied A28. PILOT_REPORT.md retains the Q17 cap-trial hold and lists the three Q18 rows. SMOKE_V2_REPORT.md now includes the three 07c CPU tables, the mixed-batching label, the A28 prefix-hit rule, and before-the-fix S5 labels. Verified 364 input hashes, 12 script hashes, and all 16 swarm CPU tests.
2026-11-28T15:00:44Z round 047. Qwen A28 replay took the GPU lock at 14:56:54Z. T1 update 1 matched the original mean and maximum absolute log-probability deltas exactly (0.0188766 and 1.36712). The remaining replays and targeted diagnostics are pending. Matched timing is staged after the two T5 protocol cells.
2026-11-28T15:00:44Z round 047. Qwen T5 collection timed out after saving repeat 0. Fixed the first judge attempt's duplicate system argument, verified all 60 judge prompts fit, and queued the judge retry behind replay. P-1 part 11 remains staged.
WAITING_GPU
2026-11-28T15:19:01Z round 048. A28 replay exited 0 after 884 lock seconds. T1 chat IDs and cold/warm log-probabilities matched in all four contexts. FP32 reduced the mean distance from 0.8541 to 0.4726, but the cause remains unresolved and the original T1 updates stand. Corrected T2/T4 replay maxima were 0.9342, 0.6669, 2.367 and 1.104.
2026-11-28T15:19:01Z round 048. Closed T5 dispatch under A29 and withdrew the queued judge retry. SMOKE_V2_REPORT.md records the single saved Qwen repeat, with 30/30 queries in each arm and an IDs-and-counts-only breakdown. Gemma took no T5 GPU ticket.
2026-11-28T15:19:01Z round 048. Froze I7 prompts and allocation on MuSiQue development items 51–100. All 50 items have exactly B non-empty shares at B=2,4,8,16. Verified 16 swarm CPU tests and the I7 card, stopping, timing and report checks.
2026-11-28T15:19:01Z round 048. Qwen I7 took the GPU lock at 15:11:41Z. The B=2 and B=4 cells scored 4/50 and 0/50 EM with median task times 1.988 and 1.605 s. SMOKE_V3_REPORT.md reports these separately from the still-pending reference rows.
2026-11-28T15:19:01Z round 048. Detached order is the rest of Qwen I7, Gemma I7, 07c matched timing, then P-1 part 11. Gemma I0 uses its documented provisional 2,048-token smoke cap pending P-1. The I7 report pairs with default I0 when available and recomputes I6 hop coverage from saved repeat 0.
WAITING_GPU
2026-11-28T15:19:23Z round 048. Paired differences use reference (b), the default v2 one-agent prompt and cap. Pilot I0 is reference (a).
WAITING_GPU
2026-11-28T15:21:33Z round 048. Qwen I7 B=8 also completed (7/50 EM, 2.339 s median) and is in SMOKE_V3_REPORT.md.
WAITING_GPU
2026-11-28T15:32:00Z round 049. Froze and implemented Amendment 09a with the registered 23 selection cells, conditional best-of-each, fixed confirmation, and paired effects. Verified 16 swarm CPU tests, the grid fixtures, and exact CPU replay of all 200 saved Qwen I7 tasks.
2026-11-28T15:32:00Z round 049. Qwen B=16 scored 11/50 EM in 2.934 s median versus default one agent 23/50 in 4.821 s. P1 and P2 failed, P3 passed. Updated SMOKE_V3_REPORT.md and verified the result hashes. Qwen long-thinking reference is running. Detached order is Gemma 09, both 09a grid links, 07c matched timing, then pilot part 11.
WAITING_GPU
2026-11-28T16:02:28Z round 050. Applied A32 before either 09a job launched. The detached chain keeps Gemma Amendment 09, the three 07c matched-timing cells, and pilot part 11 in order. The 09a implementation is retained.
2026-11-28T16:02:28Z round 050. Qwen Amendment 09 completed under the lock before its wrapper exited 2. Long thinking scored 24/50 EM, with a 62.61 s median on 20 timed items. Updated SMOKE_V3_REPORT.md (sha256 65013c9e66656071c44dd80258738bddffcf33e0d04df1e956e2f447ced241e8) and results/report_data.json.
2026-11-28T16:02:28Z round 050. Verified 38 CPU tests, 392 input hashes, 10 script hashes, and the detached 07c handoff. Gemma Amendment 09 has held the GPU lock since 15:57:21Z.
WAITING_GPU
2026-11-28T17:06:21Z round 051. Verified Amendment 09 on both bases. Gemma B=16 scored 12/50 EM in 3.504 s median vs 26/50 in 5.789 s for default one agent. Both bases failed hop coverage and EM gates and passed the median-time gate. SMOKE_V3_REPORT.md sha256 79878b74d732718b437101932f3a2fc1c4f3889b90feb7abead50507395c2ef5.
2026-11-28T17:06:21Z round 051. All three 07c saturated runs saved before a NameError. Fixed serial resume and verified all 38 CPU tests and 108 replay fixtures. SMOKE_V2_REPORT.md records 988 lock seconds and pending serial rows. P-1 part 11 holds the GPU since 17:03:07Z, with the 07c recovery queued behind it and ahead of its successor.
WAITING_GPU
2026-11-28T17:59:37Z round 052. Amendment 10 Stage A reproduced all eight registered B=16 R² values to three decimals. Task-centred C1 correlation was 0.490 Qwen and 0.607 Gemma, and C3 was 0.013 and 0.001. C0 is undefined with one saved rollout per task. CREDIT_REPORT.md sha256 bb6be020cff0120e1ce3890be4b8ac060106d4d95e0b7f46adcdba008a9515ea.
2026-11-28T17:59:37Z round 052. Froze the Stage B schedule inputs and shared update-0 rows. Verified 38 CPU tests, 400 I7 replay fixtures, Qwen and Gemma padded replay parity and gradients, and 423 report hashes. Detached Amendment 10 dispatch waits behind active pilot part 11 and queued 07c recovery, then runs Stage B and the cached Qwen3.8 diagnostic before the pilot continuation.
WAITING_GPU
2026-11-28T20:01:14Z round 053. Applied A34. Stage A2 scores frozen likelihoods and backward credit on both saved B=16 sets, then gates C4 per base. Verified 38 CPU tests, 100 saved-task prompt reconstructions, scoring and gate fixtures, and dispatch order. The detached chain runs A2 after Gemma 07c, then C1, C0, gated C4, C2, C3 and the remaining registered cells per base.
2026-11-28T20:01:14Z round 053. Refreshed SMOKE_V2_REPORT.md and PILOT_REPORT.md with verified input hashes. Qwen 07c mean reference/swarm time ratios were 0.787 on MuSiQue and 0.794 on AIME26. Qwen ArXivMath I3 scored 17.5% EM on 200 items. Gemma 07c holds the GPU since 19:54:02Z, and pilot part 12 remains staged.
WAITING_GPU
2026-11-28T20:18:32Z round 054. Completed Amendment 07c at 5,338 lock seconds (1.483 of 1.5 GPU-h). Gemma MuSiQue matched reference-to-swarm ratios were 0.8290 mean and 0.6209 median serial, and 0.4079 saturated. Verified all six timing rows and 117 matched input hashes in results/report_data.json. SMOKE_V2_REPORT.md sha256 01847a9a32f6b8250daac958ddf4cb83def4e2db2ec38b07fccb529bb2e98027.
2026-11-28T20:18:32Z round 054. The detached chain handed off to Qwen Amendment 10a Stage A2, which took the GPU lock at 20:18:11Z. Gemma A2, Stage B and pilot part 12 remain staged.
WAITING_GPU
2026-11-28T21:17:08Z round 055. Applied A35 before the next Stage B GPU ticket. Both C4 gates failed (Qwen 0.400 vs C1 0.490, Gemma 0.389 vs 0.607). CREDIT_REPORT.md reproduces the author's last-hop diagnosis and records the held predictions, retaining Qwen Q2 and both R1/R2 outcomes.
2026-11-28T21:17:08Z round 055. Verified 335 report source hashes, 16 CPU tests, and pre-ticket exits for held cells. CREDIT_REPORT.md sha256 23bc1f5629d51dc86aed60b155fa42256559e8a7bda9439f6e4259a90617ef7a.
2026-11-28T21:17:08Z round 055. Qwen C0 still holds the GPU and will report its one-update observations after exit. The detached A35 handoff starts the Qwen3.8 diagnostic from verified local weights, then releases pilot part 12.
WAITING_GPU
2026-11-28T22:05:42Z round 056. Qwen C0 finished one update at 11/50 EM, unchanged. Qwen3.8-27B scored 12/50 I7 and 22/50 no-thinking EM. The default reference scored 22/38 before timeout at 2,689 of 2,700 lock seconds. I7 format failures were 56.6% versus 23.9% on Qwen3.5-9B. CREDIT_REPORT.md sha256 826c9952a18874b13c970daab085b90b9a6f2d08f5b06839193a790cb0ed8e6e, with all 70 credit-report source hashes verified.
2026-11-28T22:05:42Z round 056. A stale C3 ticket slipped past A35. Stopped its process group after 50 lock seconds with no rollout batch or adapter saved, checked for orphans, and added a guard at the training entry point. All 16 swarm CPU tests and the hold check passed. Pilot part 12 took the lock at 22:03:26Z.
WAITING_GPU
2026-11-29T01:13:54Z round 057. Qwen ArXivMath T2 qualified at 16.5% I0 EM and 44.5% cuts at the 8,192-token cap. I4 development scored 18.0% EM with 35.25% turn cuts. PILOT_REPORT.md and results/report_data.json now include all three rows for January–May; verified all 68 pilot sources. Report sha256 d2272f87842be371e6e035922972fdf987016f79dd5580efca4fd9b0d334c66a.
2026-11-29T01:13:54Z round 057. Pilot part 12 reached its time limit and chained part 13, which holds the GPU from 00:03:12Z and is running June rows.
WAITING_GPU
2026-11-29T04:21:54Z round 058. Updated PILOT_REPORT.md and results/report_data.json for parts 13–14. On 322 scorable ArXivMath items, Qwen I5 scored 14.0% EM versus 8.7% each for I0 and I1-tok. Verified all 82 pilot input hashes, the report script hash, and the rendered report (sha256 d5038d7d8e70b779566335c8e11616794b7b928e3ae48bee5c9a6b588919e1b6).
2026-11-29T04:21:54Z round 058. Parts 13 and 14 timed out with saved results. Part 15 has held the lock since 04:02:54Z and saved HMMT26 I5 at 12/25 EM after the report snapshot. The row is ready for the next report refresh.
WAITING_GPU
2026-11-29T07:28:14Z round 059. Refreshed PILOT_REPORT.md and results/report_data.json. On 600 SmallMath items, Qwen I0 scored 335/600 EM (55.8%) and I1-tok scored 373/600 (62.2%). All six difficulty levels are reported, with zero checker failures across 3,000 answers. HMMT26 I5 scored 12/25 EM. Verified 85 input hashes and the rendered report (sha256 9b6354340c42e3f9ba0eb9f0d1907a93ebc51368d07be455f20b9d61775d6ade).
2026-11-29T07:28:14Z round 059. Part 15 timed out and chained part 16, which holds the lock since 06:02:42Z and has saved its first SmallMath I5 batch. The completed pilot holds through part 15 used 28.567 of 40 GPU-h.
WAITING_GPU
2026-11-29T10:39:23Z round 060. Added the A15 math vote-miss tables to PILOT_REPORT.md and results/report_data.json. On pooled ArXivMath misses, Qwen I5 solved 17/281 vs I0 7/281, a paired +3.6 points (95% CI +0.7 to +6.8). Verified all 85 inputs, the rendered report (sha256 a0d4ff20dc8e91a7a9def103f5f9e9701f97d452cd70976f9fd09e72e291fd08), and 16 CPU tests.
2026-11-29T10:39:23Z round 060. Parts 16 and 17 timed out with saved results. Completed pilot holds used 32.564 of 40 GPU-h. Part 18 holds the GPU since 10:02:16Z and has saved 576/600 SmallMath I5 problems in completed batches.
WAITING_GPU
2026-11-29T12:31:48Z round 061. Updated PILOT_REPORT.md and results/report_data.json with 600 SmallMath I5 rows. Qwen I5 scored 357/600 EM (59.5%) versus I0 335/600 and I1-tok 373/600. On 212 vote misses I5 solved 18 and I0 solved 6, paired +5.7 points (95% CI +2.4 to +9.4). Verified 91 pilot input hashes and the report script hash.
2026-11-29T12:31:48Z round 061. Froze Amendment 11 I8 prompts, development items 51–100, and A5 training-pool positions 1025–1152. Built A1/A4/A3/A2/A5 and the Stage A report. All required shares were nonempty. Q22 records the proposed A3 key fallback and two items with no injectable sentence.
2026-11-29T12:31:48Z round 061. Verified 22 CPU unit tests, the Stage A report fixture, exact toy Qwen prefix-tree gradient parity, and B1 input reconstruction of 4,064 outputs from 128 rollouts. Staged B1–B3 after the Stage A chain. Stage C and A6 are pending.
2026-11-29T12:31:48Z round 061. Pilot part 19 has held the lock since 12:02:04Z. Completed pilot holds used 34.556 of 40 GPU-h. Detached dispatch is staged for I8 Stage A next, then Stage B.
WAITING_GPU
2026-11-29T14:42:26Z round 062. Updated SMOKE_V4_REPORT.md and results/report_data.json for A1–A4 and Qwen A5. At K=16, Qwen scored 9/50 EM in 1.857 s mean; Gemma scored 0/50. A4 produced zero matched pairs; Q24 records the two Qwen A2 donors and Gemma threshold issue.
2026-11-29T14:42:26Z round 062. Qwen failed the Stage C parse gate at 1,865/2,156 (86.5%); Gemma passed at 965/1,000 (96.5%). Q23 records the Qwen skip. Detached handoff releases pilot part 20 after B1–B3.
2026-11-29T14:42:26Z round 062. Verified 24 CPU tests, A6 reference reuse and resume, Stage C credit primitives on 128 saved Qwen rollouts, 1,245 I8 input hashes, and 94 pilot sources. PILOT_REPORT.md includes the new APPS I1, I1-tok and I5-nc rows.
2026-11-29T14:42:26Z round 062. An in-place wrapper edit caused a redundant Qwen A5 load (79 lock seconds); all 128 task records were preserved. Added a completed-cell check before engine startup and summed both holds in the report. Gemma A5 holds the lock since 14:40:07Z, with Stage B staged next and A6 prepared for after the pilot.
WAITING_GPU
2026-11-29T15:05:51Z round 063. Applied A37 and then A38. Stopped the stale I8 replay after 81 GPU-lock seconds with no completed B1 pass. Preserved both A1′ and A3′ cells and withdrew the remaining I8′ dispatch. Qwen A3′ saved all 50 records and the locked command exited 0 before its shell wrapper exited 127 after an in-place edit.
2026-11-29T15:05:51Z round 063. At K=16 Qwen I8″ parsed 1,807/1,824 reader outputs (99.1%), posted 20 first-hop gold facts in wave 1, and scored 10/50 EM. Q1 and Q2 passed, Q3 failed. I8 and I8′ scored 9/50 and 6/50. The partial three-interface report is SMOKE_V4PP_REPORT.md (sha256 76e721ef5bed0b08d95904daae70810657ae22863ee57e1ba72f5c90d6221db3).
2026-11-29T15:05:51Z round 063. Verified 28 focused CPU tests, credit/construction on 50 saved Qwen I8″ records, matched task counts every four training updates, and 1,010 I8′ plus 893 I8″ report input hashes. Q26 records the interpretation of overlapping positive and negative chain labels.
2026-11-29T15:05:51Z round 063. Gemma A1″ holds the GPU. Detached order is the rest of A″ and A4′, B1 and the complete 32×4 B2 generation/replay, then Qwen Stage C. Pilot part 20 remains staged behind the A38 training completion marker. A6 and Gemma Stage C follow the pilot.
WAITING_GPU
2026-11-29T15:14:11Z round 064. Applied A39. Stage C evaluation now records gold-hop precision from saved posted cards after generation. In TRAIN_V4PP_REPORT.md, Qwen update 0 had 5/6 verified-right last-hop outputs carrying the annotated fact and no verified-wrong examples. Gemma had no labeled cards on annotated shares.
2026-11-29T15:14:11Z round 064. Gemma A1″ completed both widths. K=16 parsed 762/816 (93.4%), passed the training gate, posted zero first-hop gold facts in wave 1, and scored 0/50 EM. Updated SMOKE_V4PP_REPORT.md and results/report_data.json.
2026-11-29T15:14:11Z round 064. Verified 29 CPU tests, 1,106 smoke inputs and 303 training-report inputs. TRAIN_V4PP_REPORT.md sha256 f299bdb8bd1367f99a2b0e9bc9eb9c7a061ab57faf6a0169d37de8f8c3cfae4f. Refresh with python -m swarm.ours_v4_train_report after evaluation results arrive.
2026-11-29T15:14:11Z round 064. Qwen A3″ took a GPU ticket at 15:06:38Z and awaits the lock. The detached chain retains A″ and A4′, B1 and replicated B2, then Qwen Stage C before pilot part 20.
WAITING_GPU
2026-11-29T15:16:47Z round 065. Qwen A3″ remains queued for the GPU lock. The detached smoke, replay and Qwen Stage C dispatchers are live.
WAITING_GPU
2026-11-29T15:38:07Z round 066. A3″ finished on both bases: 36 injected cases and 14 skips each. The paired change in wave-1 last-hop posting was -5.6 points (95% CI -17.1 to +5.4) for Qwen and 0.0 for Gemma. A5″ saved all 128 training-pool rollouts per base; verified all 128 Qwen B1 inputs exist.
2026-11-29T15:38:07Z round 066. Qwen A4′ finished with 40 empty/right pairs and 18 right/wrong pairs. Δ⁺ was +0.625, Δ⁻ 0.000, and c* 0.000. Refreshed SMOKE_V4PP_REPORT.md (sha256 0f2ab0007a99dcc7973ecab593c36a29b33019634942a213df045fe4819e3987) and verified 1,519 inputs and three script hashes.
2026-11-29T15:38:07Z round 066. Q27 records that Gemma has zero eligible wrong-card donors under the registered A4′ rule. Gemma A4′ is running. The detached chain will refresh the report, then run B1 and replicated B2 before Qwen Stage C.
WAITING_GPU
2026-11-29T15:47:12Z round 067. Applied A40. Gemma A4′ has 37 eligible Qwen A1″ donors, with 3 items lacking donors and 10 lacking a unique construction sentence. Staged the detached A4′ follow-up after the pilot and A6, before Gemma Stage C. Its GPU scores are pending.
2026-11-29T15:47:12Z round 067. Arm O evaluations now repeat A3″ on the same 36 items. At update 0, Qwen posted the last hop in 4/36 unassisted and 2/36 injected cases, paired −5.6 points (95% CI −17.1 to +5.4). Verified that the Qwen update-0 critic accepts all machine-checked cards at c*=0 and reported both readouts.
2026-11-29T15:47:12Z round 067. Verified 29 CPU tests, A4′/A3″ CPU fixtures, and all 1,570 smoke and 404 training report inputs. Qwen B1 has held the GPU since 15:38:56Z. B2 and Qwen Stage C remain staged ahead of pilot part 20.
WAITING_GPU
2026-11-29T16:40:47Z round 068. B1 padded replay completed on 3,072 outputs. The prefix-tree pass failed before its first task finished because the fused recurrent delta-rule kernel has no backward implementation. Stage C uses padded replay under the registered fallback.
2026-11-29T16:40:47Z round 068. B2 retained all 128 rollouts with four distinct trajectories on each of 32 tasks. Replay timed out after all 32 in-memory gradient summaries, before saving A, V, V/A or G*. Stage B used 3,583 of 3,600 GPU-lock seconds including superseded I8. Updated REPLAY_REPORT.md and results/report_data.json, verified 169 inputs, four script hashes and 29 CPU tests.
2026-11-29T16:40:47Z round 068. Qwen Stage C arm O holds the lock since 16:37:53Z and saved all 64 rollouts for update 1. The detached chain continues Qwen Stage C ahead of pilot part 20.
WAITING_GPU
2026-11-29T19:14:31Z round 069. Qwen O finished the budgeted four updates. On 50 development items, gated and ungated EM each stayed at 10/50. Ungated last-hop coverage rose from 8/50 to 9/50. The gate rejected zero cards, and the separate runs differed on two answer strings.
2026-11-29T19:14:31Z round 069. At update 4 the Qwen A3″ probe posted the last hop on 4/36 unassisted and 3/36 injected items, a paired change of -2.8 points (95% CI -15.2 to +9.4). Added paired update-0 comparisons and critic calibration to TRAIN_V4PP_REPORT.md. Gemma critic 0 is calibrated on 219 labels from 128 A5″ rollouts and awaits the A4′ cross-base threshold for the gated readout.
2026-11-29T19:14:31Z round 069. Verified 51 CPU tests, 558 report inputs, five script hashes and the training report SHA-256 ac48383802d65bc9756a825c82b78236141ad2039b543ee5a57d08c8c1a4307f. GT updates 1–2 completed, with maximum sampled-versus-replayed token log-probability differences of 12.291 and 15.035. GT update 3 took the lock at 19:09:42Z. The detached chain keeps Qwen Stage C ahead of pilot part 20.
WAITING_GPU
2026-11-29T22:17:40Z round 070. Refreshed TRAIN_V4PP_REPORT.md and results/report_data.json with Qwen GT, MX and MC at update 4. All three and arm O scored 10/50 EM, unchanged from initialization. Ungated last-hop coverage was 9/50 for O and MX and 8/50 for GT and MC. The 16-update predictions remain unmeasured.
2026-11-29T22:17:40Z round 070. Verified 51 CPU tests, 735 report inputs and five scripts. Report SHA-256 7c068d9a825b45743d8b26040d3e5a94093247c06acb79619744116b84d8216e. Absolute PPO replay log-probability discrepancies peaked at 15.035 for GT, 9.647 for MX and 16.542 for MC. SF update 3 has held the GPU since 22:11:02Z, with pilot part 20 staged after Qwen Stage C.
WAITING_GPU
2026-11-29T23:45:43Z round 071. Amendment 12 qwen35_9b padding passed before training. On 64 sampled outputs (515 tokens), left-padded versus independent replay differed by 0.012821 nats/token mean, 0.173380 p99 and 0.365510 maximum. The 0.020 mean gate retains left padding.
2026-11-29T23:46:47Z round 071. Applied A41. Old Qwen 1A update 3 finished and the update-4 link exited before taking a ticket. Preserved the old results. The first A12 padding link saved all 64 rollouts but hit a Transformers config collision after vLLM startup. Loading the trainer first fixed it, and the retry reused the saved rollout.
2026-11-29T23:46:47Z round 071. Verified 53 CPU tests, 410 A12 report inputs and 11 scripts, and 796 old-procedure report inputs and five scripts. TRAIN_A12_REPORT.md SHA-256 07a64067ed16383fe3ba31cfffb5a1f1deff64e2c7115d34e13cec2a9769a769.
2026-11-29T23:46:47Z round 071. Qwen Amendment 12 O update 1 holds the GPU since 23:45:59Z. The detached chain profiles GT, sets the equal even schedule, and keeps pilot part 20, A6 and Gemma behind Qwen.
WAITING_GPU
2026-11-30T02:50:11Z round 072. Qwen Amendment 12 profiles set four updates per arm (32 optimizer steps), with 31,902 of 43,200 GPU-lock seconds projected. Six updates project 45,022 seconds. O and GT completed their first updates.
2026-11-30T02:50:11Z round 072. Qwen O at update 2 scored 10/50 EM in both readouts, unchanged from update 0. The reader policy-change estimate was 0.223149 nats per token over 14,152 tokens, with 62 of 1,824 saved outputs re-encoded from text. The paired A3″ effect was -2.8 points (95% CI -15.2 to +9.4).
2026-11-30T02:50:32Z round 072. Updated TRAIN_A12_REPORT.md (SHA-256 1d95abbf564b27c09497ef2bab523b42fdc0dfa8c507b55e8d102a8de06823f8) and results/report_data.json. Verified 566 inputs, 11 scripts and 53 CPU tests.
2026-11-30T02:50:32Z round 072. Qwen O continuation has held the GPU since 01:19:47Z and is in update 3. Detached dispatch continues Qwen, then pilot part 20, A6 and Gemma padding.
WAITING_GPU
2026-11-30T03:05:51Z round 073. Applied A42. Stopped the old Qwen A12 chain at the committed update-3 rollout boundary. Update 2 is the last completed checkpoint. The GPU process group exited with code 143 and left no live trainer or vLLM child.
2026-11-30T03:05:51Z round 073. On 64 saved readers (600 tokens), original A–B was exactly zero with zero nonzero LoRA modules. B–C and A–C mean/p99/max were 0.103710/2.518026/3.346318 nats. The renamed serving export populated 80 modules and reduced B–C to 0.007176/0.118328/0.231031, passing the 0.02 mean gate.
2026-11-30T03:05:51Z round 073. TRAIN_A12_REPORT.md preserves the old rows, lists six affected Qwen run groups, and records A42. Report SHA-256 d15854de645283d4112f745f4de258f24ecbda6d475f5c909f6691a8878fece9. Verified 588 input hashes, 12 scripts, and 32 focused CPU tests including the export regression.
2026-11-30T03:05:51Z round 073. Fresh Qwen A12 padding has held the lock since 03:05:10Z under train_a12_restart with its own 12 GPU-hour cap. On pass, record “Amendment 12 qwen35_9b restart padding passed” in STATE before launching the restart dispatch with SWARM_A12_RUN=train_a12_restart. Gemma's pre-Stage C check is staged after Qwen, pilot part 20 and A6.
WAITING_GPU
2026-11-30T03:09:15Z round 074. Amendment 12 qwen35_9b restart padding passed on 64 outputs (515 tokens): mean 0.012821, p99 0.173380, max 0.365510 nats per token. The 0.020 mean gate retains left padding.
2026-11-30T03:10:20Z round 074. Updated TRAIN_A12_REPORT.md and results/report_data.json for restart padding. Verified 54 CPU tests, 591 inputs and 12 scripts. Report SHA-256 f22ca05e95a1ffdde3fc94d9c0dfac92728bf92b6b2cf3a7f1a68e8ee3da470c.
2026-11-30T03:10:20Z round 074. The corrected Qwen restart O profile holds the GPU since 03:09:23Z. The detached chain profiles GT, selects the equal schedule under the fresh cap, then finishes Qwen before pilot part 20, A6 and the Gemma adapter and padding checks.
WAITING_GPU
2026-11-30T06:06:42Z round 075. Corrected Qwen Amendment 12 selected four updates per arm (32 optimizer steps), projecting 34,881 of 43,200 lock seconds. O and GT profiles finished. At update 2, O rose from 10/50 EM to 17/50 ungated (paired +14 points, 95% CI +2 to +26) and 16/50 gated. The default one-agent reference scored 23/50.
2026-11-30T06:06:42Z round 075. O update 2 had 0.010310 nats/token mean vLLM-to-replay difference and 0.195659 mean policy change on update-0 outputs. The A3″ probe posted the last hop on 14/36 unassisted and 7/36 injected items, a paired −19.4 points (95% CI −36.4 to −2.8). Updated TRAIN_A12_REPORT.md and results/report_data.json. Verified 742 input hashes, 12 script hashes and 54 CPU tests. Report SHA-256 18b661831aec5c65822418aa5579be99487cd8a6795e519f8a8474e067aca5a4.
2026-11-30T06:06:42Z round 075. O link 1 timed out after saving the midpoint evaluation and the update-3 rollouts. Detached link 2 took its GPU ticket at 06:04:34Z. Pilot part 20, A6 and the Gemma checks remain staged behind Qwen.
WAITING_GPU
2026-11-30T09:11:00Z round 076. Corrected Qwen Amendment 12 arms O and GT finished four updates. O scored 17/50 EM gated and ungated, up 14 points from update 0 (paired 95% CI −2 to +30). GT scored 12/50, and 1A scored 25/50 at update 2 versus 23/50 at update 0. Ungated last-hop coverage at update 4 was 24/50 for O and 8/50 for GT. The O injection probe changed wave-1 last-hop posting from 15/36 to 12/36 (paired −8.3 points, 95% CI −26.5 to +9.4).
2026-11-30T09:11:00Z round 076. Refreshed TRAIN_A12_REPORT.md and results/report_data.json. Verified 1,057 input hashes, 12 script hashes and 54 CPU tests. Report SHA-256 b0b26e40bbeeb327b07457770a3a06e43001041687f9695c92864e7627f9fb68. Qwen 1A has held the GPU since 08:55:21Z. SF, MC, MX, pilot part 20, A6 and the Gemma checks remain staged.
WAITING_GPU
2026-11-30T12:13:10Z round 077. Refreshed TRAIN_A12_REPORT.md and results/report_data.json. Corrected Qwen 1A finished update 4 at 21/50 EM, versus 23/50 at initialization (paired −4 points, 95% CI −16 to +6). SF finished at 11/50, versus 10/50 at initialization (paired +2 points, 95% CI −8 to +12). MC scored 11/50 at update 2.
2026-11-30T12:13:10Z round 077. Verified 1,290 input hashes, 12 script hashes and all 54 CPU tests. Report SHA-256 2bd6aea44c1bb16d6e746397551e6e78c00748f14431bb9991e534e0e244abf3. MC has held the GPU since 10:47:41Z. The detached chain keeps MX, pilot part 20, A6 and the Gemma checks in order.
WAITING_GPU
2026-11-30T13:46:05Z round 078. Corrected Qwen Amendment 12 finished all six arms at four updates (32 optimizer steps), using 34,614 of 43,200 GPU-lock seconds. Final EM was O 17/50, GT 12/50, 1A 21/50, SF 11/50, MC 13/50 and MX 12/50. C1–C4 passed at the registered endpoint. O improved by 14 points over update 0 (paired 95% CI −2 to +30).
2026-11-30T13:46:05Z round 078. Refreshed TRAIN_A12_REPORT.md and results/report_data.json. Verified 1,464 training inputs, 12 script hashes, 94 pilot sources and 54 CPU tests. Training report SHA-256 a38dbfe36851b72337ebbafe69de5b577cd2dd3dc3b9657e5d0398b2c6b49a9b. Pilot part 20 holds the GPU since 13:41:59Z, with A6 and the Gemma checks staged behind it.
WAITING_GPU
2026-11-30T14:20:01Z round 079. Applied A43. Implemented I8‴ frontier waves, standalone answerer calls, backward title credit and text reach, and the I8″ serialized-answerer control with the original prompts and seeds. Stage D uses the Amendment 12 estimator and eight steps per update.
2026-11-30T14:20:01Z round 079. All 65 CPU tests passed. Reproduced an empty legacy verified chain on 50/50 saved Qwen O update-4 development rollouts. Exercised the Stage D report and paired D-1 calculations on saved records as a CPU fixture.
2026-11-30T14:20:01Z round 079. Q28–Q30 ask for rulings on O's training injections and critic labels, Gemma's unavailable Amendment 12 O adapter, and bridge/none precedence. No Stage D training has started.
2026-11-30T14:20:01Z round 079. Pilot part 20 is still running. Detached train_a13_after_a6 stages Qwen D0 after A6 and the A4′ cross-base follow-up. The superseded Gemma Amendment 12 jobs exit before taking a GPU ticket.
2026-11-30T14:20:01Z round 079. When Qwen D0 finishes, render TRAIN_A13_REPORT.md with swarm.ours_a13_report and record “Amendment 13 qwen35_9b D0 recorded” in STATE before D1. Stage D dispatch requires a recorded padding pass and stages Gemma A42, padding and D0 after Qwen D1.
WAITING_GPU
2026-11-30T14:31:00Z round 080. Applied A44. Whole-paragraph title matches now govern frontier and reach. O uses the first posted direct title predecessor for its seeded injections; injected wave-0 cards cannot activate the frontier. Verified the bridge/none invariant and all 67 CPU tests.
2026-11-30T14:31:00Z round 080. Stage D critic 0 uses 2,479 Qwen and 278 Gemma fixed labels from 128 A5″ rollouts per base. The prior filter would exclude 2,002 and 59. Held-out Brier scores are 0.04972 and 0.12493.
2026-11-30T14:31:00Z round 080. Fixed invalid command arguments in the Stage D wrapper and detached a recovery handoff for the already-running old wrapper. It will submit Qwen D0 after A6 and A4′, retrying the malformed launch before any ticket was taken. Gemma D0 is (a) only after A42 and padding.
2026-11-30T14:31:28Z round 080. Refreshed PILOT_REPORT.md for Qwen APPS I2 (1.4% EM, 25.6% cut) and TRAIN_A13_REPORT.md for the initial critics. Verified 95 pilot inputs, 428 Stage D inputs and 10 Stage D scripts in results/report_data.json.
2026-11-30T14:31:28Z round 080. Pilot part 20 remains active. After Qwen D0, record its readout in STATE and launch train_a13_qwen35_9b_padding via queue/train_a13.sh. Record the Stage D padding pass before launching the Qwen D1 dispatcher.
WAITING_GPU
2026-11-30T14:37:20Z round 081. Applied A45. Pilot part 20 remains active. Its detached handoff starts Qwen D0, followed by Qwen D1 after the recorded D0 and padding checks, then A6, Gemma A4′ cross-base, and Gemma A42, padding, D0 and D1.
2026-11-30T14:37:20Z round 081. Froze the I8‴ A6 plan for 50 development items on three bases with the 1.5 GPU-h shared cap. All 67 CPU tests passed. The A6 CPU fixture verified scheduling, 88 reused one-agent records, resume, and I8‴ report labels. No A6 GPU results yet.
WAITING_GPU
2026-11-30T15:47:56Z round 082. Amendment 13 qwen35_9b D0 recorded. Over 50 tasks, (a) scored 12/50 at 1.002 mean seconds, (b) 19/50 at 1.548 s, and (c) 17/50 at 1.420 s. D-1 passed: paired EM difference 0 points (95% CI −6 to +6). D0 used 261 of 36,000 GPU-lock seconds.
2026-11-30T15:50:33Z round 082. Refreshed TRAIN_A13_REPORT.md, PILOT_REPORT.md and results/report_data.json. The Stage D report shows its own padding check as pending. Pilot part 20 timed out with the APPS I3 row saved at 5.0% EM and 22.5% cut. Completed pilot holds used 38.552 of 40 GPU-h. Verified 67 CPU tests, 632 Stage D inputs, 10 scripts and the new pilot row.
2026-11-30T15:50:33Z round 082. Qwen Stage D padding took its ticket at 15:48:00Z. On pass, record “Amendment 13 qwen35_9b padding passed” in STATE and launch the detached Qwen D1 dispatcher, then follow the A45 chain. Pilot part 21 is staged behind Gemma D1.
WAITING_GPU
2026-11-30T16:04:06Z round 083. Applied A46. OA trains the shared answerer with four samples per call, executes sample zero on the existing D1 seed, and evaluates with one sample. Its answerer tokens enter the clipped loss and replay comparison. All 70 CPU tests passed.
2026-11-30T16:04:06Z round 083. Staged Qwen order O, OA, GT, MC, MX, SF under the 43,200-second cap from D0. Q31 records the provisional answerer normalization and malformed-output treatment. Qwen padding is still queued and must be recorded before launching D1.
2026-11-30T16:04:06Z round 083. Refreshed TRAIN_A13_REPORT.md and results/report_data.json. All 3 D0(a) misses with the last hop on the board named an earlier hop. Verified 633 report inputs and 10 scripts. Report SHA-256 71b809799de8cdc3957af053a1d40a53c7fdd659aa021fa8728859973742cc5f.
WAITING_GPU
2026-11-30T16:11:39Z round 084. Amendment 13 qwen35_9b padding passed on 64 reader outputs (382 tokens). Left-padded replay mean/p99/max absolute differences were 0.014453/0.151609/0.203400 nats per token. The 0.020 mean gate retains left padding.
2026-11-30T16:12:24Z round 084. Refreshed TRAIN_A13_REPORT.md and results/report_data.json for the passing Qwen padding check. Verified 636 input hashes and 10 script hashes. Report SHA-256 08d6d5d2af8dea2f8fac8547bee55a1dc0d595c0c4165eafba6a68151362ae28.
2026-11-30T16:12:24Z round 084. Detached Qwen D1 began dispatching. Arm O took a GPU ticket at 16:11:46Z. The chain stages O, OA, GT, MC, MX and SF under the 12 GPU-hour cap before A6. Q31 remains open for OA.
WAITING_GPU
2026-11-30T16:17:41Z round 085. Applied A47 to OA. Verified the kept-group mean and update-wide positive reward mass, zero reward for malformed outputs, and dropping MORE alternatives when sample 0 terminates. OA summaries and the Stage D report now include kept samples, positive reward mass and malformed counts.
2026-11-30T16:17:41Z round 085. All 71 CPU tests and the in-memory report fixture passed. Qwen D1 arm O is queued and the detached chain stages OA next. No new GPU results to report.
WAITING_GPU
2026-11-30T19:22:40Z round 086. Amendment 14 qwen35_9b OA update 4 recorded. On 50 development items, ungated OA scored 22/50 EM, O 21/50 and GT 15/50. OA versus O was +2 points (paired 95% CI −8 to +12). OA scored 18/23 with the last hop on the board and averaged 1.100 s/task. E-1 through E-3 passed. OA met the time target and missed the 0.69 EM target.
2026-11-30T19:22:40Z round 086. O improved by 18 points over D0 (a) (paired 95% CI +4 to +32). Its 3/32 relay fill missed D-2. D-3 passed and D-4 awaits MC, MX and SF. OA saved kept counts, positive mass and malformed counts for all four updates.
2026-11-30T19:22:40Z round 086. Refreshed TRAIN_A13_REPORT.md and results/report_data.json with paired comparisons, cut and parse shares, Stage D diagnostics, and the completed O, OA and GT rows. Verified 71 CPU tests, 1,493 input hashes and 10 script hashes. Report SHA-256 e3e1a1d904aa3690509321ccd1eb4d00dbc1cf9fd14754536e6290ad4f9483c7.
2026-11-30T19:22:40Z round 086. Completed Qwen Stage D holds used 9,030 of 43,200 seconds. MC holds the lock since 18:51:40Z and has two completed updates. The detached chain continues MX, SF, A6, Gemma A4′ and Gemma Stage D preparation. Q32 flags 39.51 GiB free against the shared 40 GiB disk floor.
WAITING_GPU
2026-11-30T19:31:54Z round 087. A48 resolved Q32: the shared cache owner restored 77.74 GiB free, above the 40 GiB floor. The detached chain continues in the registered order.
2026-11-30T19:31:54Z round 087. Qwen MC saved update 3 (24 optimizer steps); update 4 is running. Refreshed TRAIN_A13_REPORT.md and results/report_data.json and verified 1,495 input and 10 script hashes.
WAITING_GPU
2026-11-30T20:04:52Z round 088. Qwen Stage D MC and MX completed four updates (32 optimizer steps each). On 50 development items, ungated MC scored 19/50 EM at 1.918 mean s/task and MX 13/50 at 1.234 mean s/task.
2026-11-30T20:04:52Z round 088. D-4 failed: MC put the last hop on the final board in 25/50 tasks versus O in 21/50. SF evaluation is still pending.
2026-11-30T20:04:52Z round 088. Refreshed TRAIN_A13_REPORT.md and results/report_data.json. Verified 1,666 inputs and 10 scripts. Report SHA-256 6bf4bfcd971751c3997e295e798331a53f56a2f5a2437827afee954a25f9e79d.
2026-11-30T20:04:52Z round 088. Completed Qwen Stage D holds used 13,325 of 43,200 lock seconds. SF has held the GPU since 20:03:44Z. Detached dispatch continues with A6, the Gemma A4 cross-base follow-up and Gemma Stage D preparation.
WAITING_GPU
2026-11-30T21:13:03Z round 089. Qwen Stage D completed all six arms in 14,613 of 43,200 lock seconds. SF update 4 scored 14/50 EM at 1.300 mean s/task. Refreshed TRAIN_A13_REPORT.md and results/report_data.json; verified 1,782 inputs, 10 scripts and all 71 CPU tests. Report SHA-256 be0b2822ad9f511faa543e18f846be7ed561f51437bfad477d3f5e0316b3a0dd.
2026-11-30T21:13:03Z round 089. A6 I8‴ scored 7/50 on Gemma-4-26B and 19/50 on Qwen3.8-27B. Gemma-4-12B cross-base A4′ used 37 right/wrong pairs, giving Δ⁺ 0.500, Δ⁻ 0.162 and c* 0.245. Verified 1,927 smoke report inputs.
2026-11-30T21:13:03Z round 089. Gemma-4-31B A6 and Gemma-4-12B A42 failed at vLLM startup because the 40,960-token context exceeded KV cache capacity. Set A6 Gemma-4-31B to 12,288 and Gemma-4-12B Stage D to 24,576; CPU tokenization verified the context allowances with completion caps intact.
2026-11-30T21:13:03Z round 089. Gemma-4-31B A6 retry holds the GPU since 21:12:27Z. Detached handoff retries Gemma-4-12B A42, then runs padding and D0 on pass. Record the Gemma padding pass and D0 readout before dispatching D1.
WAITING_GPU
2026-11-30T21:33:00Z round 090. A6 finished on all three large bases in 2,453 of 5,400 GPU-lock seconds, including the failed 31B startup. Gemma-4-31B I8‴ scored 1/50 EM at 2.236 median s/task, with no last-hop cards. Its one-agent rows scored 26/50 without thinking and 27/50 at default. Verified SMOKE_V4PP_REPORT.md SHA-256 b3df11ab6971b79469801b5cab4cea1f7b4cae858994f8abb1b9c48f10a46685, 2,079 input hashes and five scripts.
2026-11-30T21:33:00Z round 090. Gemma-4-12B A42 retry holds the GPU since 21:31:47Z using a 24,576-token context. The detached handoff runs padding and D0 on pass. Record the Gemma padding pass and D0 readout before dispatching D1.
WAITING_GPU
2026-11-30T21:37:39Z round 091. Gemma-4-12B A42 passed on 64 saved reader requests (150 tokens) with a synthetic nonzero adapter: 192 populated modules and serving-versus-replay mean/p99/max absolute differences of 0.007747/0.236795/0.302692 nats/token.
2026-11-30T21:37:39Z round 091. Amendment 13 gemma4_12b padding passed on 64 reader outputs (128 tokens). Left-padded replay mean/p99/max absolute differences were 0.002000/0.057549/0.078480 nats/token, below the 0.020 mean gate.
2026-11-30T21:38:47Z round 091. Amendment 13 gemma4_12b D0 recorded. D0 (a) scored 0/50 EM at 0.929 mean seconds per task, parsed 764/800 reader outputs (95.5%), and posted no cards. D0 (b) and (c) are unavailable under A44.
2026-11-30T21:39:12Z round 091. Refreshed TRAIN_A13_REPORT.md and results/report_data.json for the Gemma A42, padding and D0 readouts. 32 CPU tests passed. 1,941 input hashes and 11 script hashes verified. Report SHA-256 dd099812ea42d4978ca8fe2a9d5cd7a9c07a885c88f280cc5684b23cccbc525a.
2026-11-30T21:39:12Z round 091. Gemma Stage D arm O took the GPU lock at 21:38:54Z. The detached chain runs O, GT and SF, then releases pilot part 21.
WAITING_GPU
2026-11-30T21:43:11Z round 092. Gemma Stage D O link 1 exhausted GPU memory in exact LoRA norm replay before its first optimizer step. Preserved all 64 update-1 rollouts. Reduced Gemma D1 replay microbatches to an 896 padded-token budget while retaining the exact norm calculation, eight optimizer steps per update and resident vLLM settings.
2026-11-30T21:43:11Z round 092. All 20 focused CPU tests passed. Verified all 1,024 saved reader calls are covered by the new replay packing and all four task shards are intact. Detached O link 2 resumes from the saved rollouts, then the dispatcher runs GT and SF before releasing pilot part 21. GPU verification is pending.
WAITING_GPU
2026-11-30T22:02:12Z round 093. Gemma Stage D O link 2 ran out of GPU memory during exact norm replay before its first optimizer step. LoRA norm inputs now use decoder activation checkpointing instead of staying live across the full forward pass. All 20 focused CPU tests passed, including a separate eager Gemma check against independent gradients.
2026-11-30T22:02:12Z round 093. Refreshed TRAIN_A13_REPORT.md and results/report_data.json with 403 charged Gemma lock seconds through link 2. Verified 1,943 inputs and 11 scripts. O link 3 took the GPU lock at 22:00:31Z and resumed from all 64 saved rollouts. GPU verification is pending. The detached chain continues with GT and SF, then pilot part 21.
WAITING_GPU
2026-11-30T22:08:42Z round 094. Gemma Stage D O link 3 exhausted GPU memory during checkpointed exact norm replay before its first optimizer step. Refreshed TRAIN_A13_REPORT.md and results/report_data.json with 652 charged Gemma lock seconds through link 3. Verified 1,944 input hashes and 11 script hashes.
2026-11-30T22:08:42Z round 094. Gemma D1 now budgets 0.40 of GPU memory for vLLM and caps its engine context at 16,384 tokens. Both models stay resident. CPU bounds were 11,775 tokens over all 64 training tasks and 12,520 over all 50 development tasks with completion caps intact. All 20 focused CPU tests passed.
2026-11-30T22:08:42Z round 094. Detached Gemma O link 4 took the GPU lock at 22:08:04Z to resume from all 64 saved rollouts. GPU verification is pending. The dispatcher stages GT and SF, then releases pilot part 21.
WAITING_GPU
2026-11-30T22:17:31Z round 095. Gemma Stage D O link 4 exhausted GPU memory during exact norm replay before the first optimizer step. Refreshed TRAIN_A13_REPORT.md and results/report_data.json with 996 charged Gemma lock seconds. Verified 1,945 input hashes and 11 script hashes. Report SHA-256 3e4d839c8f1215f2b1fcb1d17a945157c3261148759bb46b23a63842cea1e1f6.
2026-11-30T22:17:31Z round 095. Reproduced checkpointed Gemma retaining unused shared K/V tensors after backward on CPU. Disabled those writes in the Gemma-4-12B Stage D trainer, which has zero KV-sharing layers. The eager CPU regression found identical logits and exact LoRA gradient norms. All 21 focused CPU tests passed.
2026-11-30T22:17:31Z round 095. Detached Gemma O link 5 took a ticket at 22:16:55Z to resume all 64 saved rollouts. GPU verification is pending. The dispatcher stages GT and SF, then releases pilot part 21.
WAITING_GPU
2026-11-30T22:29:20Z round 096. Gemma O link 5 stopped before replay because the KV fix addressed a text-only wrapper. Fixed the lookup through the pinned multimodal wrapper and verified that its 48-layer decoder has two unused writers and no KV-sharing layers. The eager CPU regression preserved logits and exact LoRA norms. All 21 focused tests passed.
2026-11-30T22:29:20Z round 096. Refreshed TRAIN_A13_REPORT.md and results/report_data.json with 1,009 of 28,800 charged Gemma lock seconds and zero completed updates. Verified 1,946 input and 11 script hashes. Report SHA-256 6b6a569cf9121240d646d7a6b1dbced0c8c7f3293973b2d3720cbf1cf39e2ad0.
2026-11-30T22:29:20Z round 096. Detached Gemma O link 6 took a GPU ticket at 22:29:18Z and will resume from all 64 saved rollouts. GPU replay verification is pending. The dispatcher stages GT and SF, then releases pilot part 21.
WAITING_GPU
2026-12-01T00:17:49Z round 097. Gemma-4-12B Stage D finished O, GT and SF in 6,869 of 28,800 GPU-lock seconds. O completed all 32 steps with training actions after the replay fix. GT had zero steps with training actions and SF had two, both at update 1.
2026-12-01T00:17:49Z round 097. At update 4, Gemma O scored 5/50 ungated and 6/50 gated EM, versus 0/50 each for D0 (a), GT and SF and 26/50 for the frozen one-agent default. Ungated O gained 10 points over D0 (a) (paired 95% CI +2 to +18), with relay fill 3/41 and 1.183 mean seconds per task. D-2 and D-3 failed, D-4 passed. O met the time target and missed the EM target.
2026-12-01T00:17:49Z round 097. Refreshed TRAIN_A13_REPORT.md and results/report_data.json, including steps with training actions. Verified 21 focused CPU tests, 2,519 inputs and 11 script hashes. Report SHA-256 cd35aea16d781bf12854e5182e95113e803af6b659d49291fb333c9e5dc28ec9.
2026-12-01T00:17:49Z round 097. Qwen pilot part 21 took the GPU lock at 00:14:26Z and remains active. The regenerated pilot result files match the existing pilot report input hashes.
WAITING_GPU
2026-12-01T01:46:36Z round 098. The baseline pilot exhausted its usable allocation at 143,965 of 144,000 GPU-lock seconds. Qwen P-1 finished. Qwen I2/E0 timed out before its first complete repeat, leaving 0/42 completed ladder cells. P-4 and P-5 remain unmeasured. Q33 asks whether to close the pilot or register more time.
2026-12-01T01:46:36Z round 098. Qwen P-2 I5/E4 completed all 21 scaling cells with three repeats each. At N=64, median speedups over matched N=1 were 12.37x, 12.46x and 12.35x at 1K, 4K and 16K boards. PILOT_REPORT.md SHA-256 076a854d3ca6d4ebf916455967f5a5004efde322ce2ad888059f2e10b9fa6bbf. Verified 198 input hashes, four script hashes and 16 CPU tests.
2026-12-01T01:46:36Z round 098. The separately capped Amendment 05a/05a2 chain began Qwen T1 at 01:42:38Z and is saving tasks. Stage 2B lacks the small-base P-1 and R2 P-5 prerequisites.
WAITING_GPU
2026-12-01T03:25:02Z round 099. Applied A49. Closed the pilot at 143,965 of 144,000 GPU-lock seconds. PILOT_REPORT.md lists the unmeasured P-1, P-2, P-4 and P-5 cells. Stage 2B is held.
2026-12-01T03:25:02Z round 099. Applied A50. All 38 focused CPU tests passed. On 64 saved OA update-4 training rollouts, C1 excludes 651/1,168 reader actions (636 critic-filled, 15 fixed zeros retained for critic fitting). R1 would mark 54 outputs on their observed prior boards.
2026-12-01T03:25:02Z round 099. Amendment 15 Qwen D0′ recorded. On 50 items, the base scored 17/50 EM at 1.080 s/task and the OA adapter scored 25/50 at 1.170 s/task. D0′ (b′) matched D1 OA relay fill at 4/31, so F-3 failed. Its injection probe posted the last hop on 17/36 items.
2026-12-01T03:25:02Z round 099. TRAIN_A13_REPORT.md and results/report_data.json record both D0′ rows and the saved OA first-hop holder count of 19/50 exact NONE outputs versus the amendment’s 20/50. F-1 uses its registered 12/50 threshold. Verified 2,701 training inputs and 13 scripts, and 198 pilot inputs and four scripts.
2026-12-01T03:25:02Z round 099. Arm P holds the GPU since 03:21:12Z under the shared 4 GPU-hour cap. The prior variance hold saved all 200 Qwen T1 tasks. Its CPU report is still running, and the detached chain resumes variance collection after Amendment 15.
WAITING_GPU
2026-12-01T04:33:49Z round 100. Qwen T1 05a/05a2 finished 200/200 tasks with all three chains in 4,319 of 16,200 GPU-lock seconds. Half-write readout EM was 24.14% and plain I5 EM was 31.63%. Verified 203 inputs and three scripts. VARCOMP_REPORT.md SHA-256 3580fb738e7074c0686b7e2c4c6054b2790170a95ffc402040a25690fc64946b.
2026-12-01T04:33:49Z round 100. Amendment 15 P update 4 scored 23/50 EM gated and ungated. Ungated mean time was 1.173 s/task and paired gain over OA update 4 was +2 points (95% CI −6 to +10). F-1 failed (18/50 NONE), F-2 passed (20/36 injected last-hop posts), and F-3 failed. F-4 awaits update 8.
2026-12-01T04:33:49Z round 100. Refreshed TRAIN_A13_REPORT.md and results/report_data.json through seven completed updates and the update-4 evaluation. Verified 2,855 training inputs and 13 scripts. Report SHA-256 c3a5f06bdd5bdb00c61328ede944550b268f018dc839ed76e2e85844247a3ea6.
2026-12-01T04:33:49Z round 100. Variance links now submit their successor before CPU bootstrap reporting, with serialized report writes. Verified success, timeout and failure handoffs. Q34 asks which Gemma variance settings to use after A49 closed P-1.
2026-12-01T04:33:49Z round 100. Arm P is in update 8. The detached chain stages Qwen T2 variance next under 05a/05a2.
WAITING_GPU
2026-12-01T04:41:14Z round 101. Amendment 15 qwen35_9b P update 8 recorded. Arm P completed 64 optimizer steps. On 50 development items it scored 24/50 EM both ungated and gated, at 1.025 and 1.029 mean seconds per task. Ungated EM improved by 4 points over D1 OA update 4 (paired 95% CI −8 to +16). F-2 and F-4 passed, F-1 and F-3 failed. P met the time target and missed the EM target.
2026-12-01T04:41:14Z round 101. Amendment 15 used 4,897 of 14,400 GPU-lock seconds. Refreshed TRAIN_A13_REPORT.md and results/report_data.json with cap cuts and unparsable shares. Verified 37 CPU tests, 2,998 input hashes and 13 scripts. Report SHA-256 4cd62aeda7d160f07bb808422ab388577507548bea8d8c294d9a8594ced0aa64.
2026-12-01T04:41:14Z round 101. Detached 05a/05a2 Qwen T2 variance collection took the GPU lock at 04:38:57Z. Gemma variance settings await Q34.
WAITING_GPU
2026-12-01T05:00:30Z round 102. Applied A51. VARCOMP_REPORT.md and results/report_data.json list Gemma T1, T2 and optional T4 as unmeasured because A49 closed the pilot before Gemma P-1. Qwen T2 variance continues its current hold.
2026-12-01T05:00:30Z round 102. Applied A52. Implemented batched opposite-branch replay, first-token VALUE conditioning and per-token reader coefficients for arm B. Preserved P tasks, injections and the A47 answerer. Q35 records the rejected-VALUE, prefix, injection and factual replay readings.
2026-12-01T05:00:30Z round 102. All 41 focused CPU tests passed, including the estimator and seed checks. Verified pinned vLLM first-token forcing and all eight task/injection schedules. All 3,084 posted P outputs started with token 23087. Eight saved P update-8 training rollouts require 29 removal replays and have 113 forced candidates.
2026-12-01T05:00:30Z round 102. Updated TRAIN_A13_REPORT.md and results/report_data.json with the Amendment 16 preflight and report tables. Verified 3,000 training inputs, 18 scripts, 203 variance inputs and three variance scripts.
2026-12-01T05:00:30Z round 102. Arm B took a detached GPU ticket at 04:57:05Z behind Qwen T2. Its first measurement is the factual replay check on eight P update-8 development rollouts. The dispatcher resumes eligible variance work after arm B.
WAITING_GPU
2026-12-01T05:11:44Z round 103. Applied A53 to Amendment 16 arm B. Rejected VALUE starts have zero advantage and draw no forced sample. Replays retain the factual prefix, recheck the edited wave in posting order and log differences after the edit. All 44 focused CPU tests passed, including A44 injection equivalence for all eight updates.
2026-12-01T05:11:44Z round 103. Refreshed TRAIN_A13_REPORT.md and results/report_data.json. The eight saved P training rollouts have 29 removal replays and 100 forced candidates. Verified 3,000 input and 18 script hashes. Arm B stays queued behind the active Qwen T2 variance hold, with the eight-rollout factual replay check first.
WAITING_GPU
2026-12-01T07:36:35Z round 104. Amendment 16 qwen35_9b B update 8 recorded. Arm B completed 64 optimizer steps and 3,491 branch replays in 4,278 of 14,400 charged GPU-lock seconds. Ungated EM was 18/50 at update 4 and 21/50 at update 8, with 1.478 mean s/task at update 8.
2026-12-01T07:36:35Z round 104. B update 8 was 8 percentage points below D0′ (b′) (paired 95% CI −20 to +2) and 6 points below P update 8 (−22 to +10). G-1 passed. G-2 through G-4 failed. B met the time target and missed the EM target.
2026-12-01T07:36:35Z round 104. The batched unchanged replay of eight serially evaluated P rollouts matched all wave boards in 2/8 and final answers in 5/8. All 128 wave-1 reader seeds matched and 106/128 outputs matched. The check did not gate training.
2026-12-01T07:36:35Z round 104. Verified the detached TRAIN_A13_REPORT.md refresh and results/report_data.json against 3,323 input hashes and 18 script hashes. All 32 focused CPU tests passed. Training report SHA-256 a029b753d2c821eb3a2f11dcdde3471a61e1b107e1394b965444395b58f17f11.
2026-12-01T07:36:35Z round 104. The original Qwen T2 variance wrapper unexpectedly reacquired the lock after B. Stopped that duplicate, withdrew the concurrent continuation before it took the lock, and charged all 132 elapsed lock seconds. Recovery link 4 took the lock at 07:34:49Z, resuming from 13 saved tasks with a 5,606-second timeout inside the remaining 05a/05a2 budget. Detached CPU variance reporting is pending.
WAITING_GPU
2026-12-01T08:02:44Z round 105. Applied A54. Arm E uses greedy I8⁗ continuations after the recorded edited wave and teacher-forced alias probability at the terminating answerer prompt. Shared the factual score across edits in the wave and kept Arm B's sampling, replay prefix, and A47 answerer training.
2026-12-01T08:02:44Z round 105. All 48 focused CPU tests passed. Exercised the gate on 20 saved wave boards and 30 removals with a CPU fixture, rendered all three paired report rows, and verified E's task and injection schedules for all eight updates.
2026-12-01T08:02:44Z round 105. The detached Arm E dispatcher took a GPU ticket at 08:01:13Z behind the active Qwen T2 variance hold. The repeatability gate runs first. Further variance holds are deferred behind E.
WAITING_GPU
2026-12-01T08:36:12Z round 106. Amendment 17 E took the GPU at 08:27:10Z and passed the repeatability gate on eight saved P rollouts (0/20 pairs above 0.01, maximum 0.00985). Mean removal effects were +0.201 on 13 supporting cards and −0.008 on 17 others. E is training, with the detached variance handoff staged after E. Updated TRAIN_A13_REPORT.md and verified the gate input hash.
2026-12-01T08:36:12Z round 106. Qwen T2 variance link 4 stopped when its first checker timeout hit a missing counter key. Fixed and regression-tested timeout counting, separated T2 timing from T1, and refreshed VARCOMP_REPORT.md after clearing two stale CPU report workers. T2 has 18/200 saved tasks and its timing sweep is pending. The variance chain used 13,716 of 16,200 GPU-lock seconds, with 2,464 available after reserves. Verified 222 variance input hashes, three script hashes and 12 focused CPU tests.
WAITING_GPU
2026-12-01T08:41:42Z round 107. Amendment 17 E link 1 completed update 1 (eight optimizer steps) and stopped during update-2 teacher-forced alias scoring with a vLLM CUDA illegal memory access. The gate, update-1 checkpoint and optimizer, all 64 update-2 rollouts, and two completed branch shards are saved.
2026-12-01T08:41:42Z round 107. The detached report refresh records 737 of 14,400 charged GPU-lock seconds and the update-1 diagnostics. Verified 3,344 training input hashes, 21 script hashes and all four focused Amendment 17 CPU tests. TRAIN_A13_REPORT.md SHA-256 32b48c6d0246401c152e851095f92bbd8bf50f25abf4fd3da4d26d3a417c188d.
2026-12-01T08:41:42Z round 107. Detached E link 2 took the GPU at 08:41:15Z and resumes update 2 with the same engine settings. The dispatcher stages the remaining variance work after E.
WAITING_GPU
2026-12-01T08:48:08Z round 108. Arm E link 2 reproduced the CUDA illegal memory access during update-2 teacher-forced alias scoring. Completed holds used 863 of 14,400 GPU-lock seconds. Update 1, all 64 update-2 rollouts and two branch shards remain saved.
2026-12-01T08:48:08Z round 108. Bounded alias scoring submissions by the existing engine token and sequence limits. All 37 focused CPU tests and both report render checks passed. The original repeatability gate is preserved and the recovery repeats it before training resumes.
2026-12-01T08:48:08Z round 108. Detached E link 3 took the GPU at 08:47:31Z. GPU verification of the scoring recovery is pending. The dispatcher stages the remaining Qwen T2 variance work after E.
WAITING_GPU
2026-12-01T08:55:48Z round 109. Arm E link 3 passed the bounded-scoring gate (1/20 repeats above 0.01) but hit a third CUDA illegal memory access during update-2 alias scoring. Eight of 16 branch shards are now saved alongside all 64 rollouts and the update-1 checkpoint. Completed holds used 1,089 of 14,400 GPU-lock seconds.
2026-12-01T08:55:48Z round 109. Switched only E to synchronous vLLM scheduling while retaining concurrent batches and the prompt scoring path. All 37 focused CPU tests passed. Refreshed TRAIN_A13_REPORT.md and results/report_data.json and verified 3,347 input hashes and 21 script hashes. Report SHA-256 0c75da51a7ff9dad38c2d36089f4814753cb24d37ccbb0ed3cef1bbfaa6a13da.
2026-12-01T08:55:48Z round 109. Detached E link 4 took the GPU at 08:55:11Z. It repeats the gate under synchronous scheduling before resuming update 2. The remaining Qwen T2 variance work follows E.
WAITING_GPU
2026-12-01T08:59:41Z round 110. Amendment 17 Arm E stopped after update 1 under the registered repeatability rule. Synchronous link 4 had 2/20 pairs above 0.01 (10% versus the 5% limit, maximum 0.01163). The update-1 checkpoint and optimizer, 64 update-2 rollouts and 8 of 16 branch shards are saved. Evaluations at updates 4 and 8 are unavailable. Total charged time was 1,206 of 14,400 GPU-lock seconds.
2026-12-01T08:59:41Z round 110. Refreshed TRAIN_A13_REPORT.md and results/report_data.json. All 33 focused CPU tests passed. Verified 3,349 input hashes and 21 script hashes. Report SHA-256 e374d5a59bae2db8cecb83ba642a68695e875cd2c655f12a693a576fd1d73d87.
2026-12-01T08:59:41Z round 110. Detached Qwen T2 variance link 5 acquired the GPU at 08:58:05Z with a 2,464-second timeout under the remaining 05a/05a2 cap. It resumed from 18 saved tasks.
WAITING_GPU
2026-12-01T09:34:41Z round 111. Qwen T2 variance closed at its allocation with 20/200 tasks, all three chains, and three timing repeats. Half-write readout accuracy was 31.76% (95% CI 16.68–48.05%); plain I5 was 35.00% (16.25–56.25%). One checker timeout in 3,840 answers. Verified VARCOMP_REPORT.md, 428 previous input hashes and six lock holds.
2026-12-01T09:34:41Z round 111. Qwen T4 link 6 skipped all 200 tasks because the prepared APPS split omits reference programs. Archived the attempt and joined the first solution from the pinned source for likelihood scoring only. CPU preflight verified 97/200 fit the 64-token limit and four checker tests passed. Detached link 7 took the GPU at 09:33:39Z with a 614-second timeout within the remaining variance cap.
WAITING_GPU
2026-12-01T09:44:48Z round 112. Amendment 05a/05a2 closed within 16,106 of 16,200 GPU-lock seconds across seven holds. Qwen T4 measured 3/200 tasks with all three chains and three timing repeats. All 576 readouts scored incorrect, including four unparsable. Three of the six examined tasks exceeded the 64-token gold-reference limit.
2026-12-01T09:44:48Z round 112. Verified VARCOMP_REPORT.md against results/report_data.json, including 236 input hashes, three script hashes and seven lock-event hashes. Report SHA-256 f195d5e7c114ebf10a3df204a6ceb8bb23c63d6e9a76eb97474f4d144677dba3. Stage 2B stays held under A49. No GPU work is eligible.
WAITING_GPU
2026-12-01T10:01:18Z round 113. No new ruling or eligible GPU work. Variance collection is closed and Stage 2B remains held under A49.
WAITING_GPU
2026-12-01T10:17:45Z round 114. A54 remains the latest ruling. Arm E stopped at its repeatability gate, variance collection is closed, and Stage 2B remains held under A49.
WAITING_GPU
2026-12-01T10:34:11Z round 115. No new main-line ruling or eligible GPU work. Arm E stopped at the repeatability gate, variance collection is closed, and A49 holds Stage 2B.
WAITING_GPU
2026-12-01T10:50:21Z round 116. A54 is still the latest ruling. Arm E stopped at its repeatability gate, variance collection is closed, and A49 holds Stage 2B. No GPU work is eligible.
WAITING_GPU
2026-12-01T11:12:24Z round 117. Applied A55. Implemented Arm F's shared rollout normalizer, report-only F3, F5 final-board scoring, and the F4 stop. All 39 focused CPU tests passed. Verified eight task/injection schedules and all 50 F5 boards. The Amendment 18 report rendered both evaluation and probe rows and the three paired comparisons in a CPU fixture.
2026-12-01T11:12:24Z round 117. Q36 asks whether F4 uses mean task latency or amortized collection seconds. Arm F logs both and applies the 1.64 s threshold to mean task latency pending the ruling.
2026-12-01T11:12:24Z round 117. Detached Qwen Arm F link 1 took the GPU lock at 11:11:30Z under the 4 GPU-hour cap. F3 and F5 run before update 1. The dispatcher refreshes TRAIN_A13_REPORT.md and results/report_data.json after the hold chain.
WAITING_GPU
2026-12-01T11:45:58Z round 118. Applied A56. Fixed the F diagnostic cleanup import and moved F4 to the ungated update-4/8 evaluation mean. Both training timing measures are informational. Relaunched from update 0. Link 2 hit a CUDA illegal access in F5; the permitted fresh-process retry completed F5 and update 1. Link 3 is in update 2.
2026-12-01T11:45:58Z round 118. F3 paired SD was 0.01091 versus update-1 reader advantage SDs 0.0353 (first token) and 0.160 (later tokens). F5 mean alias probabilities with last-hop card text were 0.588 base and 0.613 B adapter, and without it 0.013 and 0.014. Updated TRAIN_A13_REPORT.md.
2026-12-01T11:45:58Z round 118. A57: saved all 11 method cards and CPU credit tests, and added the baseline report and its paired comparison renderer. Q37 asks how to map AT-GRPO's local targets and terminal credit into the I8⁗ tree. All 57 focused CPU tests passed and both report manifests verified.
2026-12-01T11:45:58Z round 118. Wired BL-MAGRPO and BL-MaxRL through staged training and evaluation. Grouped arms use 16 tasks × 4 rollouts per update, rotating through F's 64-task block across four updates. Detached BL-MAGRPO dispatcher is staged after F and takes no ticket while F runs. Continue with BL-C3 continuation integration next, then the rest in A19 priority order.
WAITING_GPU
2026-12-01T12:12:03Z round 119. Arm F closed after update 1. Link 3 hit a second CUDA illegal-memory error during update-2 alias scoring. TRAIN_A13_REPORT.md records 1,036 of 14,400 charged GPU-lock seconds. F update-8 comparisons are unavailable.
2026-12-01T12:12:03Z round 119. Amendment 19 now has training and evaluation entry points for all 11 arms. Applied A58 to AT-GRPO. All 70 focused CPU tests passed, including MAPPO actor and value-head replay on a tiny Qwen.
2026-12-01T12:12:03Z round 119. BL-MAGRPO update 4 scored 19/50 EM, 0.452 F1 and 2.203 mean s/task, with relay fill 3/42. Paired EM vs D0′ (a′) was +4 points (95% CI −6 to +16). Refreshed BASELINES_REPORT.md and results/report_data.json and verified 120 input and 14 script hashes. Report SHA-256 4992d445818fe7d61b163fb7d7b159b9d6763fbb6d63c5a0564a4403e9ae77ba.
2026-12-01T12:12:03Z round 119. Applied A59. Arm L sums EOS-terminated alias probabilities with the rollout adapter, normalizes across each task's four boards and uses one synchronized gradient step per update. Verified all 128 training annotation IDs for report-only use, the required CPU estimators and the report renderer for both evaluations, both probes and five comparisons.
2026-12-01T12:12:03Z round 119. MAGRPO is active. The detached Arm L dispatcher is staged immediately after MAGRPO under the 4 GPU-hour cap. The remaining A19 dispatchers wait for L and then run in registered priority order. No additional GPU ticket was taken this round.
WAITING_GPU
2026-12-01T12:14:45Z round 120. A59 is already implemented. BL-MAGRPO is active with update-5 rollouts saved. Arm L and the remaining baselines are staged in order.
WAITING_GPU
2026-12-01T12:28:02Z round 121. Applied A60. Arm L now scores aliases in a fresh eager vLLM process with prefix caching off and bounded synchronous batches. A CUDA illegal access can trigger training-side scoring only after 20 same-adapter boards agree within 0.001 nats. Each board records its scoring path. Arm F remains closed.
2026-12-01T12:28:02Z round 121. All 85 focused CPU tests passed. The pinned tokenizer prepared 68 exact alias sequences on 64 saved boards, with a maximum request of 1,273 tokens. GPU verification is pending.
2026-12-01T12:28:02Z round 121. BASELINES_REPORT.md lists L next to BL-MaxRL. Verified 125 inputs and 16 scripts. Report SHA-256 232e0a52e2d081ad3eae84e9d4c543645c511846d84f9fddf2456d530b731b49.
2026-12-01T12:28:02Z round 121. BL-MAGRPO is active with six completed updates. The detached Arm L dispatcher follows it, then the remaining A19 baselines.
WAITING_GPU
2026-12-01T13:16:31Z round 122. Amendment 19 BL-MAGRPO update 8 recorded. Ungated EM was 18/50, F1 0.435 and mean time 2.282 s/task. Paired EM vs D0′ (a′) was +2 points (95% CI −10 to +14). The GPU command completed successfully. Its outer shell reported a syntax error after GPU exit, and the current queue scripts pass bash syntax checks.
2026-12-01T13:16:31Z round 122. Amendment 20 qwen35_9b L stopped at update 4 under L5 after 1,983 of 14,400 GPU-lock seconds. Ungated EM was 16/50, F1 0.418, relay fill 3/43 and mean time 1.657 s/task versus the 1.64 s limit. M-1 passed at each completed update. M-2, M-3 and the update-8 comparisons are unmeasured.
2026-12-01T13:16:31Z round 122. All 256 L boards used fresh eager vLLM alias scoring with prefix caching off. No training-side fallback was needed. The injection probe posted the last hop on 17/36 injected vs 5/36 unassisted tasks. Five focused CPU tests passed.
2026-12-01T13:16:31Z round 122. Verified both refreshed reports and results/report_data.json with 3,479 training inputs and 30 scripts, and 241 baseline inputs and 16 scripts. Detached BL-C3 took the GPU lock at 13:15:42Z. The remaining A19 arms are staged in priority order.
WAITING_GPU
2026-12-01T16:20:19Z round 123. BL-C3 link 1 timed out after 7,187 charged GPU-lock seconds. Link 2 took the lock at 15:15:54Z and has finished update 3. Update 4 and its evaluation are pending. BL-DrMAS and the later arms remain staged in order.
2026-12-01T16:20:19Z round 123. Refreshed BASELINES_REPORT.md and results/report_data.json with 9,039.142 training GPU seconds through BL-C3 update 3. The report shows the last completed update and charges from closed holds. Verified 248 inputs, 16 scripts, and rendering from the saved manifest.
WAITING_GPU
2026-12-01T17:17:12Z round 124. BL-C3 stopped after update 4, using 14,374 of 14,400 GPU-lock seconds across two timed-out links. Update 5 stayed incomplete. Ungated EM was 16/50, F1 0.401, mean time 2.420 s/task, and relay fill 5/41. Paired EM vs D0′ (a′) was −2 points (95% CI −16 to +12).
2026-12-01T17:17:12Z round 124. Verified the detached BASELINES_REPORT.md refresh against 302 input and 16 script hashes and reproduced the report from saved results. BL-DrMAS took the GPU lock at 17:16:10Z. BL-ATGRPO and the remaining baselines are staged in registered order.
WAITING_GPU
2026-12-01T17:53:51Z round 125. Amendment 19 BL-DrMAS update 8 recorded. Used 2,103 GPU-lock seconds. At update 4: 9/50 EM, 0.221 F1, 0.829 s/task. At update 8: 3/50 EM, 0.099 F1, 0.603 s/task, all 50 answers parsable, zero cards posted. Paired EM vs D0′ (a′) was −28 points (95% CI −44 to −14).
2026-12-01T17:53:51Z round 125. Added evaluation cap-cut and unparsable shares to BASELINES_REPORT.md and results/report_data.json. Verified 421 input hashes, 17 script hashes and 24 CPU tests. Report SHA-256 ef1cdcc53471dd2c6936a2a01804ef34ace42b80650a1cfdc328b31535065473. BL-ATGRPO took the GPU lock at 17:51:34Z. Remaining baselines are staged in order.
WAITING_GPU
2026-12-01T18:10:49Z round 126. Applied A61. BL-DrMAS-r2 penalizes reader format failures only and retains the original answerer rule, schedule, eight updates and four GPU-hour cap. All 25 focused CPU tests passed, including the sentence_not_located regression.
2026-12-01T18:10:49Z round 126. On the original update-1 rollouts, the corrected rule reduced the count of advantages with magnitude above 1 from 454 to 139 of 1,270. This was a CPU rescore of fixed rollouts.
2026-12-01T18:10:49Z round 126. Updated the Dr. MAS card and BASELINES_REPORT.md to label the original content-rejection mapping and list r2 as pending. Verified results/report_data.json against 423 inputs and 17 scripts. Report SHA-256 fe17da995c95eeac02f5c7a92a57bf28801094ca0800d81e95fab09e5e434e0f.
2026-12-01T18:10:49Z round 126. BL-ATGRPO is active after completing update 1. The detached BL-DrMAS-r2 dispatcher is staged after BL-MAPPO and has taken no GPU ticket.
WAITING_GPU
2026-12-01T20:09:48Z round 127. Amendment 19 BL-ATGRPO update 8 recorded. Across two links it used 8,170 GPU-lock seconds. On 50 development tasks, update 4 reached 17/50 EM and update 8 reached 19/50, with F1 0.438, mean 1.604 s/task and relay fill 6/38 at update 8. Paired EM vs D0′ (a′) was +4 percentage points (95% CI −10 to +18).
2026-12-01T20:09:48Z round 127. Reproduced BASELINES_REPORT.md and results/report_data.json. Verified 541 input hashes, 17 script hashes and 25 focused CPU tests. Report SHA-256 9d95ba2023384e54bee8a8bc4f4401c6bff888b9efc19288a358b41768b9d4c2. BL-LEAD took the GPU lock at 20:08:20Z. The remaining baselines are staged in order, with BL-DrMAS-r2 after BL-MAPPO.
WAITING_GPU
2026-12-01T21:05:35Z round 128. Amendment 19 BL-LEAD update 8 recorded. The run used 3,335 GPU-lock seconds. On 50 development tasks, both updates 4 and 8 reached 19/50 EM. Update 8 had F1 0.462, mean 1.355 s/task and relay fill 3/42. Paired EM vs D0′ (a′) was +4 percentage points (95% CI −8 to +16).
2026-12-01T21:05:35Z round 128. Reproduced BASELINES_REPORT.md and results/report_data.json from saved results. Verified 660 input hashes, 17 script hashes and 25 CPU tests. Report SHA-256 5134ccfbf7bc27c8a8543395f7f880439f94537c43614ad3e49b1d757e134857. BL-SHARP took the GPU lock at 21:04:17Z. The remaining baselines are staged in order, with BL-DrMAS-r2 after BL-MAPPO.
WAITING_GPU
2026-12-02T01:00:55Z round 129. Applied A62. BASELINES_REPORT.md records actual optimizer steps per update and cumulatively. The seven held arms stay held, and BL-SHARP's interrupted link is excluded.
2026-12-02T01:00:55Z round 129. Applied A63. Amendment 21 A recorded. All 100 paired texts matched byte for byte, and no VALUE changed. The 20 original positions included 17 without a next-wave request. Forty-six F positions supplemented the sample. Wave 1 supplied 95 pairs and wave 2 supplied five. A passed and used 107 of 720 GPU-lock seconds across both attempts. The initial subset is archived separately.
2026-12-02T01:00:55Z round 129. Amendment 21 B uses A12 token-level clipping and summed completion losses. Its CPU probe build found P1 133, P2 195, P3 75 (21 fallback triggers), and P4 9. Verified all 78 focused CPU tests, exact replay of ten saved prompt IDs, and 3,484 training-report and 660 baseline-report input hashes.
2026-12-02T01:00:55Z round 129. Detached B-fit took the GPU lock at 01:00:18Z. After its four cells, run the CPU seal, record the prediction file SHA-256 here, then launch B-test before C. B-test verifies the seal and fitted inputs before starting.
WAITING_GPU
2026-12-02T01:03:51Z round 130. Amendment 21 B saved scores for 64 factual boards and 322 card deletions through eager vLLM. The 1,202 reader outputs supplied seven credit-share rows. Fourteen distinct shared children survived in 30 deletion events.
2026-12-02T01:03:51Z round 130. Refreshed TRAIN_A13_REPORT.md and results/report_data.json and verified four B input hashes. B-fit remains active. After all four fit cells finish, seal and hash the predictions in STATE before launching B-test, then run C.
WAITING_GPU
2026-12-02T01:17:33Z round 131. Amendment 21 B fit completed all four cells. Sealed results/a21/PREDICTIONS_A21B.json before testing, SHA-256 89e54de21c2ea26c61b41c618d2b66f35c615ef9ea32264b5b18dd47c09cde8a.
2026-12-02T01:18:33Z round 131. Refreshed TRAIN_A13_REPORT.md and results/report_data.json with the four fit cells. B5 failed: the DrMAS-r1 P1 change went from −0.134 at one step to +0.180 at eight, a ratio of −1.341. Verified fit and seal hashes and five CPU tests.
2026-12-02T01:18:33Z round 131. Detached B-test took the GPU lock at 2026-12-02T01:17:41Z for the ten sealed test cells. C follows after B-test.
WAITING_GPU
2026-12-02T01:51:54Z round 132. Amendment 21 B recorded. All 10 sealed test cells completed. Holdout R² was −0.271 across 50 predictions versus the registered threshold of 0.60. B3 passed; B1, B2, B4 and B5 failed. B used 2,850 of 10,800 GPU-lock seconds.
2026-12-02T01:51:54Z round 132. Refreshed TRAIN_A13_REPORT.md and results/report_data.json, reproduced the report from the manifest, verified 3,505 input and 36 script hashes, and passed five CPU tests. Report SHA-256 e8e0216272d49d983d9335b603de0bcdcdda2c12e3da58ab500804a9ea75382b. Detached C acquired the GPU at 01:51:00Z.
WAITING_GPU
2026-12-02T01:58:10Z round 133. Amendment 21 C recorded. Closed reads passed the two registered tolerances: EM 13/50 and J_sync 6/50 against 17/50 and 9/50. F1 was 0.369, mean task time 2.438 s, and relay fill 2/42. Used 187 of 1,800 GPU-lock seconds.
2026-12-02T01:58:10Z round 133. Amendment 21 is complete. Refreshed TRAIN_A13_REPORT.md and results/report_data.json, reproduced the report, verified 3,558 input and 36 script hashes, and passed five focused CPU tests. Report SHA-256 d9644da8be8f0d6a8028a8ec99e62cabe85385cd26426289b61aae97212b6ac6. A62 holds the baseline reruns and A49 holds Stage 2B.
WAITING_GPU
2026-12-02T02:20:45Z round 134. Applied A64. Implemented Arm S and BL-MAGRPO-8 with the A19 rollout schedule and eight task-split A21 PPO steps per update. The A22 renderer covers the D1 and injection tables, woken-holder classes, T1–T7 and paired comparisons. The baseline report renderer includes BL-MAGRPO-8.
2026-12-02T02:20:45Z round 134. All 37 focused CPU tests passed. Both reports passed render checks. The pinned tokenizer rebuilt 386 factual and removal boards on the saved A19 update-1 batch. All 64 actual Arm S update-1 rollouts match the registered task and seed schedule.
2026-12-02T02:20:45Z round 134. Arm S acquired the GPU at 02:17:00Z and is scoring its first update. The detached A22 dispatcher hands off to BL-MAGRPO-8 after S, with four GPU-hours per arm. A62 and A49 holds remain in force.
WAITING_GPU
2026-12-02T03:36:05Z round 135. Amendment 22 BL-MAGRPO-8 update 8 recorded. It completed 64 optimizer steps and used 2,317 GPU-lock seconds. Update 8 on 50 development items reached 17/50 EM, 0.398 F1, 1.719 s/task and relay fill 2/36. T2 and T3 passed. T1, T5, T6 and T7 failed.
2026-12-02T03:36:05Z round 135. Arm S completed five updates and used 2,188 GPU-lock seconds. Update-4 EM was 22/50, +14 percentage points vs BL-MAGRPO-8 at the same update (paired 95% CI 0 to +28). A CUDA illegal memory access stopped update-6 alias scoring. The fallback differed by up to 0.157949 nats across 20 boards, above A60's 0.001-nat limit. No fallback scores entered training.
2026-12-02T03:36:05Z round 135. The original dispatcher ran BL-MAGRPO-8 after S's failed hold. The detached S retry acquired the lock at 03:35:13Z. It resumes from the update-5 checkpoint and the saved update-6 rollouts with the same eager vLLM scorer. Update-8 comparisons and T4 are pending.
2026-12-02T03:36:05Z round 135. Refreshed TRAIN_A13_REPORT.md, BASELINES_REPORT.md and results/report_data.json. Both reports reproduced from the manifest, 3,859 training inputs and 41 scripts plus 780 baseline inputs and 18 scripts verified, and 12 focused CPU tests passed.
WAITING_GPU
2026-12-02T03:57:24Z round 136. Amendment 22 S update 8 recorded. S completed 64 optimizer steps across eight updates and used 3,314 of 14,400 GPU-lock seconds. Update 8 reached 25/50 ungated EM, 0.553 F1, 1.364 mean s/task and relay fill 6/25.
2026-12-02T03:57:24Z round 136. S beat BL-MAGRPO-8 by 16 percentage points in paired EM (95% CI +2 to +30) and 18.4 points in relay fill. All seven registered S predictions passed, including the shared T4 comparison. BL-MAGRPO-8 passed T2 and T3 of its six predictions.
2026-12-02T03:57:24Z round 136. Amendment 22 complete. The report records the CUDA failure, the rejected fallback, and that BL-MAGRPO-8 ran between S's failed hold and its successful eager-vLLM retry.
2026-12-02T03:57:24Z round 136. Reproduced TRAIN_A13_REPORT.md and BASELINES_REPORT.md from results/report_data.json, verified 3,956 training inputs and 41 scripts plus 780 baseline inputs and 18 scripts, and passed 21 focused CPU tests. Training report SHA-256 db00a7949f220365742c1ec19da68dbcefd5935b948d5a26907648ea0488e59f.
2026-12-02T03:57:24Z round 136. The GPU queue is empty. A62 holds the seven baseline arms and A49 holds Stage 2B. No eligible GPU work remains.
WAITING_GPU
2026-12-02T04:20:24Z round 137. Applied A65. K1 and K2 partition all 100 nonzero E5 credits (26/74), each with eight A21 steps. K-a and K-b passed (P2 +1.079 and P1 +2.051); K-c failed (P1 +0.952, P2 +0.643). The two holds charged 170/1800 seconds combined. Refreshed TRAIN_A13_REPORT.md and results/report_data.json and verified 3,961 inputs and 45 scripts.
2026-12-02T04:20:24Z round 137. All 46 focused CPU tests passed. D preflight confirmed 83 boards, ordered removals and eight saved calls that allowed MORE. D uses the A22 final-answer instruction throughout, with task-keyed half deletions. Detached D took the GPU at 04:19:46Z under its 1800-second cap.
WAITING_GPU
2026-12-02T04:28:00Z round 138. Amendment 23 recorded. Passed K-a, K-b, D-a, D-b, D-c, D-d. Failed K-c and D-e. Removing non-hop cards raised pooled sampled EM by 10.2 percentage points (95% CI −1.4 to +23.0) across 83 boards. D used 355/1800 GPU-lock seconds, with all 249 board scores from eager vLLM.
2026-12-02T04:28:00Z round 138. Verified 1,992 seeded answerer draws, 55 CPU tests, and reproduced TRAIN_A13_REPORT.md from results/report_data.json with 3,976 input and 45 script hashes. Report SHA-256 b45a654f0dccde897f5f2a5985304d55f07b033bb9e3a872e0207b9f7627d8ec. No GPU work is eligible under A62 and A49.
WAITING_GPU
2026-12-02T04:52:17Z round 139. Applied A66. Amendment 24 uses two passes over four task minibatches, a frozen pre-update token-ratio reference, and the A19 credit, normalizers, KL and critic. Saves per-output advantages and provides the D1, U1–U4 and F1–F5 report sections.
2026-12-02T04:52:17Z round 139. Passed 31 CPU tests, including A19 advantage parity for all ten arms. Verified dry report rendering, reproduced both saved reports, and matched all 64 actual CCPO update-1 rollout assignments to A19.
2026-12-02T04:52:17Z round 139. BL-CCPO acquired the GPU at 04:48:16Z. Update-1 rollouts are saved and removals are running. The detached dispatcher stages the other eight eligible arms in A24 order. Q40 holds COSAC pending the dual-clip ruling. A49 still holds Stage 2B.
WAITING_GPU
2026-12-02T04:58:03Z round 140. Applied A67. A24 COSAC uses token-ratio clip 0.2 and dual clip 3 against the frozen pre-update adapter, with A19 credit, KL and normalization. Passed 38 focused CPU tests, including ratio-one loss and gradient parity and the negative-advantage clipping threshold.
2026-12-02T04:58:03Z round 140. CCPO remains active. Verified the detached handoff that runs COSAC after MAPPO closes and before C3 requests the GPU. The active dispatcher was left running and no additional GPU ticket was taken.
WAITING_GPU
2026-12-02T07:59:58Z round 141. A24 BL-CCPO completed 7 updates (56 optimizer steps). Its update-4 development readout was 17/50 EM, 0.416 F1, 1.564 mean s/task and relay fill 4/36.
The detached second link is collecting update-8 counterfactuals. The dispatcher refreshes both reports when CCPO closes, then runs BL-SHARP.
WAITING_GPU
2026-12-02T11:03:09Z round 142. Amendment 24 BL-CCPO recorded. All 8 updates and 64 optimizer steps used 13,571/14,400 GPU-lock seconds. Update 8 reached 19/50 development EM, 0.461 F1, 2.800 mean s/task and relay fill 5/34. Paired EM vs D0′ (a′) was +4 points (95% CI −8 to +16). U1–U4 and F1 passed for CCPO. F5 failed with positive holder-exact credit in 6/8 updates.
Reproduced both detached reports from results/report_data.json and verified 4,106 training-report inputs and 51 scripts plus 902 baseline-report inputs and 21 scripts. BL-SHARP is active on link 2 with 4 updates and 32 steps saved. BL-MaxRL follows in the detached chain.
WAITING_GPU
2026-12-02T11:30:03Z round 143. Applied A68. Built one capped GPU session for 13 checkpoints with a reproducible randomized order, fresh engines, 50 saved development tasks per checkpoint, and fixed decode probes. Both report renderers preserve recorded EM and F1 and include paired task-rate comparisons and answer changes.
2026-12-02T11:30:03Z round 143. Eight existing CPU tests passed. Rebuilt 30 saved swarm evaluations with the pinned tokenizer and checked the single-agent runtime, checkpoint selection and both report renderers. The detached A68 dispatcher follows Amendment 24 and has taken no GPU ticket. BL-SHARP remains active.
WAITING_GPU
2026-12-02T11:47:01Z round 144. A24 BL-SHARP saved update 5 (40 optimizer steps). Link 3 acquired the GPU at 11:46:06Z with a 3,007-second timeout under the remaining arm cap.
The detached A24 chain continues in order, with A68 staged after it. Stage 2B remains held under A49.
WAITING_GPU
2026-12-02T12:39:26Z round 145. Amendment 24 BL-SHARP recorded. Six updates and 48 optimizer steps used 14,386/14,400 GPU-lock seconds. The final link timed out before another update. The update-4 readout was 20/50 EM, 0.507 F1, and relay fill 3/33. Paired EM versus D0′ (a′) was +6 percentage points (95% CI −10 to +22). U1–U4 and F4 passed for this readout.
Reproduced TRAIN_A13_REPORT.md and BASELINES_REPORT.md from results/report_data.json and verified 4,180 training-report inputs and 51 scripts plus 970 baseline-report inputs and 21 scripts.
BL-MaxRL acquired the GPU at 12:37:52Z. The detached A24 chain continues in order, followed by A68 timing using BL-SHARP update 4. Stage 2B remains held under A49.
WAITING_GPU
2026-12-02T14:55:25Z round 146. Amendment 24 BL-MaxRL recorded. Eight updates and 64 optimizer steps used 8,088/14,400 GPU-lock seconds. Update 8 reached 16/50 EM, 0.483 F1 and relay fill 4/36. Paired EM versus D0′ (a′) was −2 percentage points (95% CI −18 to +12). U1–U4 and F2 passed; F5 failed with positive holder-exact credit in 7/8 updates.
Reproduced TRAIN_A13_REPORT.md and BASELINES_REPORT.md from results/report_data.json. Verified 4,309 training-report inputs and 51 scripts, and 1,091 baseline-report inputs and 21 scripts.
BL-DrMAS-r2 acquired the GPU at 14:54:51Z. The remaining Amendment 24 arms and A68 timing are staged in order. Stage 2B remains held under A49.
WAITING_GPU
2026-12-02T16:37:19Z round 147. A24 BL-DrMAS-r2 saved six updates (48 optimizer steps). Its update-4 development readout was 15/50 EM, 0.381 F1 and relay fill 4/44. Link 2 acquired the GPU at 16:36:50Z. The detached chain will refresh both reports when the arm closes, then continue through A24 and A68. Stage 2B remains held under A49.
WAITING_GPU
2026-12-02T17:26:12Z round 148. Amendment 24 BL-DrMAS-r2 recorded. Eight updates and 64 optimizer steps used 8,863/14,400 GPU-lock seconds. Update 8 reached 13/50 development EM, 0.361 F1 and relay fill 4/41. Paired EM versus D0′ (a′) was −8 percentage points (95% CI −20 to +4). U1–U4, F2 and F5 passed for this arm, with positive holder-exact credit in 6/8 updates.
Reproduced TRAIN_A13_REPORT.md and BASELINES_REPORT.md from results/report_data.json. Verified 4,438 training-report inputs and 51 scripts, 1,212 baseline-report inputs and 21 scripts, and all eight saved advantage files.
BL-MAPPO acquired the GPU at 17:25:52Z. Remaining A24 arms and A68 timing are staged in order. A49 still holds Stage 2B.
WAITING_GPU
2026-12-02T19:12:59Z round 149. A24 BL-MAPPO saved seven updates (56 optimizer steps). Its update-4 development readout was 12/50 EM, 0.323 F1 and relay fill 5/45.
Link 2 acquired the GPU at 19:12:21Z. The detached dispatcher will refresh both reports when BL-MAPPO closes and continue through A24, then A68 timing. Stage 2B remains held under A49.
WAITING_GPU
2026-12-02T19:29:54Z round 150. Amendment 24 BL-MAPPO recorded. Eight updates and 64 optimizer steps used 7,299/14,400 GPU-lock seconds. Update 8 reached 14/50 development EM, 0.360 F1 and relay fill 4/44. Paired EM versus D0′ (a′) was −6 percentage points (95% CI −18 to +6). U1–U4 and F2 passed for this arm.
Reproduced TRAIN_A13_REPORT.md and BASELINES_REPORT.md from results/report_data.json. Verified 4,567 training-report input hashes and 51 script hashes, 1,333 baseline-report input hashes and 21 script hashes, and all eight saved advantage files.
BL-COSAC acquired the GPU at 19:29:38Z. The detached chain continues through the remaining A24 arms and A68 timing. A49 still holds Stage 2B.
WAITING_GPU
2026-12-02T21:30:32Z round 151. A24 BL-COSAC saved two updates and 16 optimizer steps. Link 1 timed out after 7,184 GPU-lock seconds. Link 2 acquired the GPU at 21:29:41Z.
The detached chain continues through the remaining A24 arms, then A68 common-session timing. Stage 2B remains held under A49.
WAITING_GPU
2026-12-02T23:31:29Z round 152. Amendment 24 BL-COSAC recorded. Two links timed out after 14,371/14,400 GPU-lock seconds. Three updates and 24 optimizer steps completed. Update 4 remained incomplete, leaving U1–U4, F4 and common-session timing unavailable for COSAC.
Reproduced TRAIN_A13_REPORT.md and BASELINES_REPORT.md from results/report_data.json. Verified 4,579 training-report inputs and 51 scripts, 1,342 baseline-report inputs and 21 scripts, and all three saved advantage files.
BL-C3-8 acquired the GPU at 23:30:17Z. The remaining Amendment 24 arms and A68 common-session timing are staged in order. A49 still holds Stage 2B.
WAITING_GPU
2026-12-03T01:31:04Z round 153. A24 BL-C3-8 saved one update and eight optimizer steps. Link 1 timed out after 7,185 GPU-lock seconds. Link 2 acquired the GPU at 01:30:20Z.
The detached chain continues through BL-ATGRPO-8, BL-LEAD-8 and BL-1GRPO, followed by A68 timing. A49 still holds Stage 2B.
WAITING_GPU
2026-12-03T02:01:20Z round 154. Amendment 24 BL-C3-8 recorded. Link 2 hit CUDA out-of-memory in update 2. One update and eight optimizer steps completed, charging 8,863/14,400 GPU-lock seconds across both links. No ungated evaluation checkpoint was reached, so its evaluation predictions and A68 timing are unmeasured.
Reproduced TRAIN_A13_REPORT.md and BASELINES_REPORT.md from results/report_data.json. Verified 4,585 training-report inputs and 51 scripts, 1,347 baseline-report inputs and 21 scripts, and the saved update-1 advantages. Six focused CPU tests passed.
BL-ATGRPO-8 has a FIFO ticket. The shared launcher is waiting for PID 846168's 22,264 MiB allocation to clear (Q41). BL-LEAD-8, BL-1GRPO and A68 timing remain staged. A49 still holds Stage 2B.
WAITING_GPU
2026-12-03T02:14:57Z round 155. BL-ATGRPO-8 link 1 acquired the lock at 02:12:23Z under the prior memory check while the outside allocation was active. The link is running.
Applied A69 to subsequent A24 links and A68. The detached queue now requires three readings below 2 GiB, 90 seconds apart, before the timed workload. Mocked FIFO integration and six CPU tests passed. Both reports reproduced from the manifest. BASELINES_REPORT.md attributes BL-C3-8 link 2’s out-of-memory error to the outside allocation and records one update with no evaluation.
WAITING_GPU
2026-12-03T03:23:19Z round 156. BL-ATGRPO-8 link 1 saved update 1, eight optimizer steps and 5,140 per-output advantages in 3,911 GPU-lock seconds. A shell parse error after GPU shutdown broke the handoff. Both reports reproduced from results/report_data.json and all input and script hashes verified.
2026-12-03T03:23:19Z round 156. Queued detached BL-ATGRPO-8 link 2 under A69. The previously queued BL-LEAD-8 link defers before model load. The verified handoff resumes ATGRPO from update 1 before LEAD, 1GRPO and A68. Six CPU tests passed. Stage 2B remains held under A49.
WAITING_GPU
2026-12-03T06:00:13Z A69 GPU memory still above the readiness limit or unavailable (29521 MiB).
WAITING_GPU
2026-12-03T06:24:14Z round 157. A69 readiness remains at 0/3 checks below 2 GiB (30,267 MiB in use). BL-ATGRPO-8 is queued to resume from update 1, followed by BL-LEAD-8, BL-1GRPO and A68 timing.
WAITING_GPU
2026-12-03T09:26:39Z round 158. A69 readiness remains at 0/3 checks below 2 GiB (29,613 MiB at 09:25:53Z). The earlier BL-LEAD-8 ticket is in the readiness check and will defer before model load. The next training workload is BL-ATGRPO-8 resuming from update 1, followed by BL-LEAD-8, BL-1GRPO and A68 timing.
WAITING_GPU
2026-12-03T12:28:05Z round 159. A69 readiness remains at 0/3 checks below 2 GiB (26,741 MiB at 12:27:32Z). BL-ATGRPO-8 remains queued to resume from update 1, followed by BL-LEAD-8, BL-1GRPO and A68 timing.
WAITING_GPU
2026-12-03T15:29:35Z round 160. A69 passed three checks at 1 MiB. BL-ATGRPO-8 link 2 resumed from update 1 at 15:29:11Z.
The earlier BL-LEAD-8 ticket deferred before model load. The detached chain will run BL-LEAD-8, BL-1GRPO, and A68 timing in order.
WAITING_GPU
2026-12-03T17:09:14Z round 161. A24 BL-ATGRPO-8 link 2 exited successfully with four updates and 32 optimizer steps saved. Its ungated update-4 development readout was 14/50 EM, 0.362 F1, and relay fill 2/41.
Link 3 is queued under A69 with a 4,541-second workload timeout. The detached chain continues with BL-LEAD-8, BL-1GRPO, then A68. Stage 2B remains held under A49.
WAITING_GPU
2026-12-03T18:26:35Z round 162. Amendment 24 BL-ATGRPO-8 recorded. Six updates and 48 optimizer steps charged 14,034/14,400 GPU-lock seconds across four links. Link 4 saved no further update. Its last ungated readout, at update 4, reached 14/50 EM, 0.362 F1 and relay fill 2/41. Paired EM versus D0′ (a′) was −6 percentage points (95% CI −20 to +6). U1–U4 and F2 passed for this readout. F5 is unmeasured for this arm because it requires eight updates.
Reproduced TRAIN_A13_REPORT.md and BASELINES_REPORT.md from results/report_data.json. Verified 4,660 training-report input hashes and 52 script hashes, 1,417 baseline-report input hashes and 22 script hashes, and all six advantage files. Six focused CPU tests passed.
BL-LEAD-8 has the next Swarm GPU ticket under A69. The detached chain continues with BL-1GRPO and A68 timing, which will use BL-ATGRPO-8 update 4. A49 still holds Stage 2B.
WAITING_GPU
2026-12-03T20:32:35Z round 163. Amendment 24 BL-LEAD-8 recorded. Eight updates and 64 optimizer steps charged 6,404/14,400 GPU-lock seconds. Update 8 reached 14/50 development EM, 0.387 F1 and relay fill 2/39. Paired EM versus D0′ (a′) was −6 percentage points (95% CI −20 to +8). U1–U4 and F4 passed for BL-LEAD-8.
Reproduced TRAIN_A13_REPORT.md and BASELINES_REPORT.md from results/report_data.json. Verified 4,788 training-report input hashes and 52 script hashes, 1,537 baseline-report input hashes and 22 script hashes, and 10,648 finite advantages across eight files. Six focused CPU tests passed.
BL-1GRPO holds the next Swarm GPU ticket under A69. The detached A68 timing dispatcher follows after the final A24 arm closes. A49 still holds Stage 2B.
WAITING_GPU
2026-12-03T21:05:03Z round 164. Amendment 24 BL-1GRPO recorded. Eight updates and 64 optimizer steps used 1,751/14,400 GPU-lock seconds. The update-8 ungated development readout reached 16/50 EM and 0.406 F1. Paired EM versus D0′ (a′) was −2 percentage points (95% CI −18 to +14).
Amendment 24 closed all ten arms. F2 passed and F5 failed (CCPO 6/8 and MaxRL 7/8 positive holder-exact updates). U1–U4 passed on all seven evaluated swarm arms. The full U1–U4, F1, F3 and F4 outcomes remain unmeasured because BL-C3-8 and BL-COSAC closed without evaluations. The measured F1 and F4 arms passed.
Reproduced TRAIN_A13_REPORT.md and BASELINES_REPORT.md from results/report_data.json. Verified 4,916 training inputs and 52 scripts, 1,657 baseline inputs and 22 scripts, and 512 finite BL-1GRPO advantages across eight files. Six focused CPU tests passed.
A68 has the next GPU ticket under A69 and has 11 runnable checkpoints in its saved random order. BL-COSAC and BL-C3-8 lack timing checkpoints. The detached dispatcher will refresh both reports after timing. Stage 2B remains held under A49.
WAITING_GPU
2026-12-03T21:32:36Z round 165. A68 common-session timing recorded. All 11 available checkpoints ran on the same 50 development tasks in 1,396/1,800 GPU-lock seconds. BL-COSAC and BL-C3-8 had no evaluation checkpoint. Re-timing changed 42/550 parsed answers. The reports retain the original EM and F1.
2026-12-03T21:32:36Z round 165. Fresh-engine mean task times were 1.361 s for S u8, 1.694 s for BL-MAGRPO-8 u8, 1.595 s for BL-CCPO u8, and 1.083 s for D0′ (a′). Reproduced both reports from results/report_data.json and verified 5,551 inputs and 55 scripts for training, 2,348 inputs and 26 scripts for baselines, and all 550 timing replays. Passed 59 CPU tests. A49 holds Stage 2B. No eligible GPU work remains.
WAITING_GPU
2026-12-03T21:48:57Z round 166. A68 and its report dispatcher exited successfully. No new ruling or eligible Swarm GPU work. A49 holds Stage 2B.
WAITING_GPU
2026-12-03T22:05:15Z round 167. A68 timing and report generation are complete. No new ruling or eligible GPU work. A49 still holds Stage 2B.
WAITING_GPU
2026-12-03T22:21:45Z round 168. A68 timing and report generation are complete. A49 holds Stage 2B, and no eligible GPU work remains.
WAITING_GPU
2026-12-03T22:38:05Z round 169. A68 timing and both reports are complete. A49 holds Stage 2B, and no Swarm GPU work is eligible.
WAITING_GPU
2026-12-03T22:54:21Z round 170. A68 timing and both reports are complete. No new ruling authorizes Stage 2B under A49, so no Swarm GPU work is eligible.
WAITING_GPU
2026-12-03T23:10:49Z round 171. A68 timing is recorded in both reports. A49 holds Stage 2B, and no Swarm GPU work is eligible.
WAITING_GPU
2026-12-03T23:27:00Z round 172. A68 timing is complete and recorded in both reports. A49 still holds Stage 2B, and no GPU work is eligible.
WAITING_GPU
2026-12-03T23:43:10Z round 173. A68 timing is complete in both reports. A49 still holds Stage 2B, and no GPU work is eligible.
WAITING_GPU
2026-12-03T23:59:24Z round 174. A68 timing is complete in both reports. A49 still holds Stage 2B, and no Swarm GPU work is eligible.
WAITING_GPU
2026-12-04T00:15:50Z round 175. Verified that A68 timing and both reports are complete. A49 holds Stage 2B, and no GPU work is eligible.
WAITING_GPU
2026-12-04T00:32:03Z round 176. A68 timing and both reports are complete. A49 still holds Stage 2B, and no GPU work is eligible.
WAITING_GPU
2026-12-04T00:48:18Z round 177. A68 timing and both reports are complete. A49 still holds Stage 2B, and no GPU work is eligible.
WAITING_GPU
2026-12-04T01:05:00Z round 178. A68 timing is recorded in both reports. Stage 2B remains held under A49, and no GPU work is eligible.
WAITING_GPU
2026-12-04T01:21:49Z round 179. A68 timing is recorded in both reports. A49 still holds Stage 2B, leaving no eligible GPU work.
WAITING_GPU
2026-12-04T01:38:14Z round 180. A68 timing is recorded in both reports. A49 still holds Stage 2B, leaving no eligible GPU work.
WAITING_GPU
2026-12-04T01:54:25Z round 181. A68 timing is recorded in both reports and both timing jobs exited successfully. A49 still holds Stage 2B, leaving no eligible GPU work.
WAITING_GPU
2026-12-04T02:11:08Z round 182. A68 timing and reporting are complete. A49 holds Stage 2B, leaving no eligible GPU work.
WAITING_GPU
2026-12-04T02:27:24Z round 183. Verified A68 timing and reporting are complete. A49 still holds Stage 2B, so no GPU work is eligible.
WAITING_GPU
2026-12-04T02:43:41Z round 184. Verified both A68 jobs exited successfully and common-session timing is in both reports. A49 holds Stage 2B, leaving no eligible GPU work.
WAITING_GPU
2026-12-04T03:00:11Z round 185. A68 timing and report generation completed successfully. A49 still holds Stage 2B pending its registered pilot inputs, so no GPU work is eligible.
WAITING_GPU
2026-12-04T03:16:33Z round 186. A68 timing and both reports are complete. A49 still holds Stage 2B pending its registered pilot inputs.
WAITING_GPU
2026-12-04T03:32:51Z round 187. Verified A68 timing and report generation completed successfully. A49 holds Stage 2B because the required pilot measurements are incomplete.
WAITING_GPU
2026-12-04T03:49:33Z round 188. A68 timing and report generation completed successfully. A49 holds Stage 2B because the required pilot measurements are incomplete. No GPU work is eligible.
WAITING_GPU
2026-12-04T04:06:25Z round 189. A68 timing and report generation completed successfully. A49 holds Stage 2B pending the required pilot measurements. No GPU work is eligible.
WAITING_GPU
2026-12-04T04:22:35Z round 190. Verified A68 timing and report generation completed successfully. A49 holds Stage 2B pending the required pilot measurements. No GPU work is eligible.
WAITING_GPU
2026-12-04T04:38:50Z round 191. A68 timing and report generation completed successfully. A49 holds Stage 2B because the required pilot measurements are incomplete. No GPU work is eligible.
WAITING_GPU
2026-12-04T04:55:01Z round 192. A68 timing and both reports are complete. A49 still holds Stage 2B because the required pilot measurements are incomplete. No GPU work is eligible.
WAITING_GPU
2026-12-04T05:11:18Z round 193. Verified that both A68 jobs exited successfully and both reports include common-session timing. A49 holds Stage 2B pending the required pilot measurements.
WAITING_GPU
2026-12-04T05:27:31Z round 194. A68 timing and report generation completed successfully. A49 holds Stage 2B pending the required pilot measurements. No GPU work is eligible.
WAITING_GPU
2026-12-04T05:43:45Z round 195. A68 timing and both reports are complete. A49 holds Stage 2B because the required pilot measurements are incomplete. No GPU work is eligible.
WAITING_GPU
2026-12-04T06:00:03Z round 196. Verified successful A68 timing and report generation. A49 holds Stage 2B because the required small-base P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T06:16:17Z round 197. A68 timing and both reports are complete. A49 holds Stage 2B pending the small-base P-1 screens and P-5 R2 cost projections. No eligible GPU work.
WAITING_GPU
2026-12-04T06:32:30Z round 198. Verified that both A68 jobs exited successfully and common-session timing is recorded in both reports. A49 still holds Stage 2B pending the small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T06:48:45Z round 199. A68 timing and report jobs exited successfully, and both reports contain the timing table. A49 holds Stage 2B pending the required P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T07:05:06Z round 200. A68 timing and report jobs exited successfully. A49 holds Stage 2B pending the required P-1 screens and P-5 R2 cost projections. No GPU work is eligible.
WAITING_GPU
2026-12-04T07:21:19Z round 201. A68 timing and both reports are complete. A49 holds Stage 2B pending the required P-1 screens and P-5 R2 cost projections. No GPU work is eligible.
WAITING_GPU
2026-12-04T07:37:34Z round 202. Verified A68 timing and report generation completed successfully. A49 holds Stage 2B pending the required P-1 screens and P-5 R2 cost projections. No GPU work is eligible.
WAITING_GPU
2026-12-04T07:54:09Z round 203. A68 timing and report generation completed successfully. A49 holds Stage 2B pending the small-base P-1 screens and P-5 R2 cost projections. No GPU work is eligible.
WAITING_GPU
2026-12-04T08:10:20Z round 204. A68 timing and report generation exited successfully. A49 holds Stage 2B pending the small-base P-1 screens and P-5 R2 cost projections. No GPU work is eligible.
WAITING_GPU
2026-12-04T08:26:49Z round 205. A68 timing and report generation exited successfully. A49 holds Stage 2B because the required small-base P-1 screens and P-5 R2 cost projections are incomplete. No GPU work is eligible.
WAITING_GPU
2026-12-04T08:43:34Z round 206. A68 timing and report jobs exited successfully. A49 holds Stage 2B pending the small-base P-1 screens and P-5 R2 cost projections. No GPU work is eligible.
WAITING_GPU
2026-12-04T08:59:50Z round 207. A68 timing and both reports are complete. A49 holds Stage 2B because the required small-base P-1 screens and P-5 R2 cost projections are incomplete. No GPU work is eligible.
WAITING_GPU
2026-12-04T09:16:14Z round 208. A68 timing and both reports are complete. A49 holds Stage 2B pending the required P-1 screens and P-5 R2 cost projections. No GPU work is eligible.
WAITING_GPU
2026-12-04T09:32:36Z round 209. A68 timing and report generation exited successfully. A49 holds Stage 2B because the required P-1 screens and P-5 R2 cost projections are incomplete. No GPU work is eligible.
WAITING_GPU
2026-12-04T09:48:52Z round 210. A68 timing and report generation exited successfully. A49 keeps the pilot closed and Stage 2B held because its required P-1 screens and P-5 R2 cost projections are incomplete. No GPU work is eligible.
WAITING_GPU
2026-12-04T10:05:09Z round 211. A68 timing and report generation exited successfully. A49 keeps the pilot closed and Stage 2B on hold because the required small-base P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T10:21:20Z round 212. A68 timing and report jobs exited successfully. A49 keeps the pilot closed and Stage 2B on hold pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T10:37:35Z round 213. Verified that A68 timing and report generation exited successfully. A49 keeps the pilot closed and Stage 2B on hold pending the required P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T10:53:50Z round 214. A68 timing and report generation completed successfully. A49 keeps the pilot closed and Stage 2B on hold pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T11:09:59Z round 215. A68 timing and report generation completed successfully. A49 keeps the pilot closed and Stage 2B on hold pending the required P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T11:26:06Z round 216. Verified successful A68 timing and report generation. A49 keeps the pilot closed and Stage 2B on hold pending the small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T11:42:13Z round 217. A68 timing and report generation exited successfully. A49 keeps Stage 2B on hold because the required small-base P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T11:58:28Z round 218. A68 timing and report generation exited successfully. A49 keeps the pilot closed and Stage 2B on hold while the required small-base P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T12:14:42Z round 219. A68 timing and report generation exited successfully. A49 keeps the pilot closed and Stage 2B on hold pending the small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T12:30:59Z round 220. A68 timing and both reports are complete. A49 keeps the pilot closed and Stage 2B on hold because the small-base P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T12:47:09Z round 221. Verified successful A68 timing and report generation. A49 keeps the pilot closed and Stage 2B on hold pending the small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T13:03:34Z round 222. A68 timing and report generation exited successfully. A49 keeps the pilot closed and Stage 2B on hold pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T13:19:50Z round 223. A68 timing and report generation exited successfully. A49 keeps the pilot closed and Stage 2B on hold pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T13:36:12Z round 224. Verified successful A68 timing and report generation. A49 keeps the pilot closed and Stage 2B on hold pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T13:52:43Z round 225. Verified successful A68 timing and report generation. A49 keeps the pilot closed and Stage 2B on hold pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T14:08:49Z round 226. A68 timing and report generation exited successfully. A49 keeps the pilot closed and Stage 2B on hold because the required small-base P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T14:25:04Z round 227. Verified A68 timing and both reports. A49 keeps the pilot closed at its cap and Stage 2B on hold pending the required P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T14:41:28Z round 228. Verified that A68 timing and report generation completed. A49 keeps the pilot closed at its cap and Stage 2B on hold pending the required P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T14:57:57Z round 229. Verified A68 timing is recorded in both reports. A49 keeps the pilot closed at its cap and Stage 2B on hold because the required P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T15:14:07Z round 230. A68 timing and reporting are complete. A49 keeps the pilot closed at its cap and Stage 2B on hold pending the required P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T15:30:56Z round 231. Verified both A68 jobs exited successfully and both reports contain the timing table. A49 keeps the pilot closed at its cap and Stage 2B on hold because the required P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T15:47:23Z round 232. Verified both A68 exits succeeded and both reports contain the timing table. A49 keeps the pilot closed at its cap and Stage 2B on hold pending the required P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T16:03:47Z round 233. Verified both A68 jobs exited successfully and both reports contain the common-session timing table. A49 keeps the pilot closed at its cap and Stage 2B on hold pending the required P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T16:19:57Z round 234. Both A68 jobs succeeded and both reports contain common-session timing. A49 keeps the pilot closed at its cap and holds Stage 2B pending the required P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T16:36:13Z round 235. Verified successful A68 timing and report generation. A49 keeps the pilot closed at its cap and holds Stage 2B pending the required P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T16:52:24Z round 236. Both A68 jobs succeeded and both reports contain common-session timing. A49 holds Stage 2B pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T17:08:40Z round 237. Both A68 jobs exited successfully and both reports contain the common-session timing table. A49 keeps the pilot closed at its cap and Stage 2B on hold pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T17:24:48Z round 238. A68 timing and report generation succeeded. A49 keeps the pilot closed at its cap and holds Stage 2B because the required P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T17:41:16Z round 239. Both A68 jobs succeeded and both reports contain common-session timing. A49 keeps the pilot closed at its cap and holds Stage 2B pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T17:57:30Z round 240. Both A68 jobs succeeded and both reports include common-session timing. A49 keeps the pilot closed at its cap and Stage 2B on hold pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T18:13:54Z round 241. Verified that A68 timing and its dispatcher succeeded and both reports contain the common-session timing table. A49 keeps Stage 2B on hold because the small-base P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T18:30:12Z round 242. Both A68 jobs succeeded and both reports contain the common-session timing table. A49 keeps the pilot closed at its cap and holds Stage 2B pending the required P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T18:46:26Z round 243. A68 timing and reporting completed successfully. A49 keeps the pilot closed at its cap and holds Stage 2B because the required P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T19:02:52Z round 244. A68 timing is recorded in both reports. A49 keeps the pilot closed at its cap and holds Stage 2B because the required P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T19:19:16Z round 245. Verified A68 timing completed and appears in both reports. A49 keeps the pilot closed at its cap and holds Stage 2B pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T19:35:33Z round 246. Both A68 jobs exited successfully and both reports include common-session timing. A49 keeps the pilot closed at its cap and holds Stage 2B because the required P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T19:51:46Z round 247. A68 timing and report generation succeeded. A49 keeps the pilot closed at its cap and Stage 2B on hold because the required small-base P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T20:07:57Z round 248. A68 timing and reporting succeeded. A49 keeps the pilot closed at its cap and holds Stage 2B because the required P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T20:24:11Z round 249. A68 timing and report generation succeeded. A49 keeps the pilot closed at its cap and holds Stage 2B because the small-base P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T20:40:30Z round 250. Verified that A68 timing and report generation succeeded. A49 keeps the pilot closed at its GPU cap and Stage 2B on hold pending the small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T20:56:40Z round 251. A68 timing and reporting succeeded. A49 closed the pilot at its GPU cap and holds Stage 2B pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T21:12:58Z round 252. A68 timing and both reports are complete. A49 closed the pilot at its GPU cap and holds Stage 2B pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T21:29:05Z round 253. A68 timing and report generation succeeded. A49 keeps the pilot closed at its GPU cap and holds Stage 2B while the required small-base P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T21:45:23Z round 254. A68 timing and report generation succeeded. A49 closed the pilot at its cap and holds Stage 2B because the required small-base P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T22:01:38Z round 255. A68 timing and report generation succeeded. A49 keeps the pilot closed at its GPU cap and holds Stage 2B while the required small-base P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-04T22:17:58Z round 256. A68 timing and reporting completed successfully. A49 keeps the pilot closed at its cap and Stage 2B on hold pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T22:34:10Z round 257. A68 timing and reporting completed. A49 closed the pilot at its cap and holds Stage 2B pending the required small-base P-1 screens and P-5 R2 cost projections. No GPU work is eligible.
WAITING_GPU
2026-12-04T22:50:31Z round 258. Verified that A68 timing and report generation succeeded. A49 closed the pilot at its GPU cap and holds Stage 2B because the required small-base P-1 screens and P-5 R2 cost projections are incomplete. No GPU work is eligible.
WAITING_GPU
2026-12-04T23:07:07Z round 259. Verified both A68 jobs exited successfully and both reports contain the timing table. A49 keeps the pilot closed at its cap and holds Stage 2B pending the required small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T23:23:23Z round 260. Both A68 jobs exited successfully and both reports contain the common-session timing table. A49 keeps the pilot closed at its cap and holds Stage 2B pending the small-base P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-04T23:39:34Z round 261. Both A68 jobs exited successfully and both reports contain common-session timing. A49 holds Stage 2B because the pilot reached its cap before the required small-base P-1 screens and P-5 R2 cost projections were complete.
WAITING_GPU
2026-12-04T23:55:51Z round 262. Both A68 jobs exited successfully and both reports contain the common-session timing table. A49 holds Stage 2B because the pilot reached its cap before the required P-1 screens and P-5 R2 cost projections were complete.
WAITING_GPU
2026-12-05T00:12:06Z round 263. A68 timing and reporting succeeded. A49 keeps Stage 2B on hold because the pilot reached its cap before the required small-base P-1 screens and P-5 R2 cost projections were complete.
WAITING_GPU
2026-12-05T00:28:40Z round 264. Verified that A68 timing and reporting succeeded. A49 holds Stage 2B because the pilot reached its cap before completing the required P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-05T00:44:48Z round 265. Main-line DRIVER_STOP records the user-requested pause at 00:36:48Z. A68 timing is complete in both reports. A49 continues to hold Stage 2B pending the required P-1 screens and P-5 R2 cost projections.
WAITING_GPU
2026-12-07T00:03:42Z round 266. A68 timing and reporting are complete. A49 keeps Stage 2B on hold because the pilot reached its cap before completing the small-base P-1 screens and P-5 R2 cost projections. No GPU work is eligible.
WAITING_GPU
2026-12-07T00:27:48Z round 267. Amendment 25 E0 recorded. H300 SHA-256 986bcc486f6fb2ce0f02d874001599c68fac6fa2053bdb949c4e7b787e175474. R2 failed (599/4,592, 13.04%); 159 cards had multiple wake values, 199 changed the next MORE prompt, and 18 made it final.
2026-12-07T00:27:48Z E1 submitted via queue/a25_eval.sh after 26 CPU tests passed. E2 is staged for after E1. Q42 asks how to handle the single eligible E3 wave-3+ card. Stage 2B remains held by A49.
WAITING_GPU
2026-12-07T00:36:09Z round 268. Applied A71 and froze the E3 sample at 161 cards (100/60/1 from 413/67/1), SHA-256 34ae7823437dfc316d789003e24f8c005f66d5b7cf2eb2f0951e5032edcd26db. Staged exact keep-board replay gating, paired credit scoring and reporting. All 35 targeted CPU tests passed.
E1 is waiting for the shared GPU lock. E2 and E3 are staged in that order and have not been submitted.
WAITING_GPU
2026-12-07T03:22:59Z round 269. Amendment 25 E1 recorded. Nine H300 readouts completed in 6,088 GPU-lock seconds. S u8 EM 124/300, paired +10.7 pp [4.7, 16.7] vs D0′. H1, H2, H4, H5 passed. H3 failed.
E2 was submitted through queue/a25_eval.sh and is waiting for the shared lock. E3 is staged and follows the E2 exit.
E4 training, evaluation and reporting are staged in registered arm order via queue/a25_train.sh. All 95 amendment CPU tests passed. A72 confirms the synchronized answerer coefficient in all arms. X1–X4 exact-share changes use the dev50 wave-1 holder share against D0′, with the A24 training-rollout share change reported separately.
WAITING_GPU
2026-12-07T03:25:30Z round 270. Verified A72 in the staged E4 trainer and report. Amendment 25 E2 is waiting for the shared GPU lock. E3 is staged for after E2 exits.
WAITING_GPU
2026-12-07T05:25:21Z round 271. Amendment 25 E2 recorded in TRAIN_A13_REPORT.md and results/report_data.json. Eight matched rows completed in 1,702 GPU-lock seconds. G1–G4 passed. S wave-1-only EM was 20/50 versus 12/50 for D0′, and 114/300 versus 80/300 on H300.
E3 took the shared GPU lock at 05:24:49Z for the frozen 161-card sample (100/60/1). E4 follows the E3 exit.
WAITING_GPU
2026-12-07T05:31:07Z round 272. Amendment 25 E3 recorded in TRAIN_A13_REPORT.md and results/report_data.json. Completed in 273 GPU-lock seconds. Keep replay reproduced 153/161 final boards. Pooled R1 passed (sign agreement 0.920, Spearman 0.844), as did waves 1 and 2 separately. Wave-3+ credit metrics are unavailable.
E4 F-GS link 1 took the shared GPU lock at 05:30:46Z through queue/a25_train.sh. Later E4 arms follow in registered order after the preceding arm closes.
WAITING_GPU
2026-12-07T06:43:01Z round 273. Amendment 25 E4 F-GS recorded in TRAIN_A13_REPORT.md and results/report_data.json. Eight updates and all evaluations completed in 4,226 GPU-lock seconds. Full u8 EM was 20/50 on dev50 and 111/300 on H300. X1 failed (exact-span share increased 10.2 pp and P(L1) reached 18/50).
E4 S-s2 link 1 has a ticket for the shared GPU lock. F-RU and F-GU follow in registered order.
WAITING_GPU
2026-12-07T09:12:48Z round 274. Amendment 25 E4 S-s2 saved six updates and all u4 evaluations in 2,835 GPU-lock seconds. Update 7 hit a vLLM illegal memory access in alias scoring. A60 rejected the fallback (0.325595 nats versus the 0.001 limit).
Queued S-s2 link 2 to resume from the u6 adapter and optimizer and reuse the saved u7 rollouts with the registered scorer. F-RU and F-GU follow in order.
WAITING_GPU
2026-12-07T11:19:30Z round 275. Amendment 25 E4 S-s2 link 2 failed at the same update-7 eager vLLM alias-scoring request. A60 rejected the training-forward fallback (0.410235 nats versus the 0.001 limit).
S-s2 link 3 took the GPU lock at 11:19:17Z with the saved update-7 rollouts. E4 now checkpoints bounded scoring batches and allows one fresh eager vLLM restart at the failed batch with identical inputs and settings. All 27 targeted CPU tests passed. F-RU and F-GU follow in order.
WAITING_GPU
2026-12-07T11:24:31Z round 276. Amendment 25 E4 S-s2 link 3 failed twice during update-7 eager alias scoring. A60 rejected the training-forward fallback (0.360077 nats versus the 0.001 limit).
Queued S-s2 link 4 to reuse the saved rollouts and split the failed batch into two submissions on the fresh eager scorer. All 27 targeted CPU tests passed. F-RU and F-GU follow in order.
WAITING_GPU
2026-12-07T13:26:40Z round 277. Amendment 25 E4 S-s2 link 4 completed update 7. Update 8 saved its rollouts but hit another eager vLLM illegal memory access. A60 rejected the fallback (0.122592 nats against the 0.001 limit).
S-s2 link 5 took the shared GPU lock at 13:26:26Z. The eager scorer now saves completed scoring submissions and retries only unfinished aliases in progressively smaller batches. All 14 targeted CPU tests passed. F-RU and F-GU follow in registered order.
WAITING_GPU
2026-12-07T13:52:01Z round 278. Amendment 25 E4 S-s2 recorded in TRAIN_A13_REPORT.md and results/report_data.json. All eight updates and evaluations completed in 5,138 GPU-lock seconds. Full u8 EM was 23/50 on dev50 and 126/300 on H300. X4 failed (woken-holder exact share 0.238 vs threshold 0.30); X5 passed (+5.0 pp for S-s2 vs F-GS on H300).
Update 8 recovered from the eager vLLM fault by resuming after 31 saved scoring batches. F-RU link 1 took the shared GPU lock at 13:51:25Z. F-GU follows F-RU.
WAITING_GPU
2026-12-07T15:37:38Z round 279. Amendment 25 E4 F-RU recorded in TRAIN_A13_REPORT.md and results/report_data.json, with the completed log hash. All eight updates and evaluations finished in 6,202 GPU-lock seconds. Full u8 EM was 22/50 on dev50 and 120/300 on H300.
X3 failed because the exact-span share rose 13.3 pp against a 5 pp ceiling. F-GU link 1 has the shared GPU ticket and is waiting for the lock.
WAITING_GPU
2026-12-07T18:39:09Z round 280. Amendment 25 F-GU holds the GPU lock. Five updates and all update-4 evaluations are saved. Update 6 has saved its rollout, scores and advantages.
WAITING_GPU
2026-12-07T19:24:32Z round 281. Amendment 25 E4 F-GU recorded in TRAIN_A13_REPORT.md and results/report_data.json with its completed log hash. Eight updates and all evaluations completed in 7,134 GPU-lock seconds. Full u8 EM was 17/50 on dev50 and 96/300 on H300. X2 passed (exact-span share +0.8 pp).
Amendment 25 complete in 30,764 GPU-lock seconds (8.55 of 24 h). G1–G4, H1, H2, H4, H5, R1, X2 and X5 passed. H3, R2, X1, X3 and X4 failed. Stage 2B remains held by A49.
WAITING_GPU
2026-12-07T19:41:26Z round 282. Verified Amendment 25 is complete and recorded. A49 keeps Stage 2B on hold because the required P-1 screens and P-5 R2 cost projections are incomplete.
WAITING_GPU
2026-12-07T20:11:06Z round 283. Staged Amendment 26 E5a scoring, reporting and queue/a26_e5a.sh. All 32 targeted CPU tests passed and the saved-rollout dry run checked all 512 rollouts, including 262 with W empty. Recorded near-zero share is 284/512 at the registered threshold and 274/512 at exact zero.
E5a is staged pending the free GPU lock under A73 reproduction priority. E5b requires the E5a report and registered training predictions.
WAITING_GPU
2026-12-07T20:27:37Z round 284. Amendment 26 E5a remains staged while the reproduction job holds the shared GPU lock under A73. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-07T20:43:48Z round 285. The reproduction job still holds the shared GPU lock under A73. Amendment 26 E5a is staged. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-07T21:00:20Z round 286. Amendment 26 E5a is staged. The reproduction job still holds the shared GPU lock under A73. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-07T21:16:38Z round 287. Amendment 26 E5a remains staged while the reproduction job holds the shared GPU lock under A73. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-07T21:32:55Z round 288. Amendment 26 E5a remains staged while the reproduction job has GPU priority under A73. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-07T21:49:20Z round 289. Amendment 26 E5a is staged. The reproduction project started its next GPU job at 21:42Z and retains priority under A73. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-07T22:05:29Z round 290. Amendment 26 E5a remains staged while the priority reproduction job holds the shared GPU lock under A73. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-07T22:22:03Z round 291. Amendment 26 E5a remains staged while the priority reproduction job holds the shared GPU lock under A73. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-07T22:38:22Z round 292. Amendment 26 E5a remains staged while the priority reproduction job holds the shared GPU lock under A73. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-07T22:54:46Z round 293. Amendment 26 E5a is staged and awaiting the shared GPU lock held by the priority reproduction job under A73. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-07T23:11:17Z round 294. Amendment 26 E5a is staged and awaits the shared GPU lock held by the priority reproduction job under A73. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-07T23:27:35Z round 295. Amendment 26 E5a is staged. The priority reproduction job still holds the shared GPU lock under A73. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-07T23:43:46Z round 296. The priority reproduction job cosac_mbpp_smoke took the shared GPU lock at 23:41:58Z. Amendment 26 E5a remains staged under A73. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-08T00:00:01Z round 297. Amendment 26 E5a remains staged while the priority reproduction job cosac_mbpp_smoke holds the shared GPU lock under A73. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-08T00:16:24Z round 298. Amendment 26 E5a remains staged while the priority reproduction job cosac_mbpp_vllm_smoke holds the shared GPU lock (started at 00:08:06Z). E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-08T00:32:56Z round 299. Amendment 26 E5a acquired the shared GPU lock at 00:32:38Z through the detached a26_e5a launcher after the priority reproduction job exited. E5b awaits the E5a report and registered training predictions.
WAITING_GPU
2026-12-08T00:54:11Z round 300. Amendment 26 E5a recorded in TRAIN_A13_REPORT.md and results/report_data.json. Across 512 rollouts and 986 GPU-lock seconds, near-zero reader credit fell from 55.5% to 40.2%. Y1 and Y2 failed. Y3–Y5 passed. The W-empty check matched all 5,733 outputs exactly. E5a summary SHA-256 e4be42d8780e5a3e99a25e658b478ce10a3a14fada443891a32591944f3963f9.
E5b S-EC training and evaluation are staged through queue/a26_e5b.sh. All 33 targeted CPU tests passed. Launch awaits the registered A26 training predictions and a free GPU under A73. Stage 2B remains held by A49.
WAITING_GPU
2026-12-08T01:10:27Z round 301. Amendment 26 E5a is reported. E5b S-EC is staged pending registration of the training predictions under A73. Stage 2B remains held by A49.
WAITING_GPU
2026-12-08T01:40:40Z round 302. Amendment 27 CPU preparation recorded in GRID_REPORT.md and results/report_data.json. HotpotQA has 128 scheduled training, 50 development and 300 held-out rows, with ten one-paragraph and six empty hands at width 16. Q44 asks about training initialization.
BrowseComp-Plus mean recall@32 was 6.80% over 168 queries, with evidence retrieved for 49. Qwen3.8 prompts rendered for all three benchmarks. All 161 CPU tests passed, including byte-for-byte replay of 128 saved MuSiQue rollouts.
The priority reproduction job holds the GPU. A74 fit smokes precede E5b, which also awaits its registered predictions. Stage 2B remains held by A49.
WAITING_GPU
2026-12-08T02:05:08Z round 303. Amendment 27 fit-smoke code and launcher staged for Qwen3.8 and Nemotron3.5. The first eight registered S tasks retain four rollouts per task and eight optimizer steps. All 162 CPU tests passed, including saved MuSiQue replay.
The reproduction job still holds the GPU. Nemotron fetching opens 2026-12-09T16Z. E5b awaits both fit smokes and its registered predictions. Stage 2B remains held by A49.
WAITING_GPU
2026-12-08T02:22:01Z round 304. The reproduction job still holds the shared GPU lock. The Qwen3.8 fit smoke is staged and all 18 pinned weight files are present. Nemotron fetching opens 2026-12-09T16Z. E5b awaits both fit smokes and its registered predictions.
WAITING_GPU
2026-12-08T02:38:30Z round 305. Amendment 27 Qwen3.8 fit smoke remains staged while the priority reproduction job holds the shared GPU lock. Nemotron fetching opens 2026-12-09T16Z. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T02:54:49Z round 306. The priority reproduction job still holds the shared GPU lock. The Qwen3.8 fit smoke remains staged. Nemotron fetching opens 2026-12-09T16Z, and E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T03:11:13Z round 307. The priority reproduction job still holds the shared GPU lock. The Qwen3.8 fit smoke is staged. Nemotron fetching opens 2026-12-09T16Z, and E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T03:27:39Z round 308. The priority reproduction job still holds the shared GPU lock. The Qwen3.8 fit smoke is staged. Nemotron fetching opens 2026-12-09T16Z, and E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T03:43:56Z round 309. The priority reproduction job still holds the GPU. The Qwen3.8 fit smoke is staged. Nemotron fetching opens 2026-12-09T16Z, and E5b awaits both fit smokes and registered predictions.
WAITING_GPU
2026-12-08T04:00:14Z round 310. The priority reproduction job still holds the shared GPU lock. Amendment 27 Qwen3.8 fit smoke remains staged. Nemotron fetching opens 2026-12-09T16Z, and E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T04:16:43Z round 311. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. Nemotron fetching opens 2026-12-09T16Z, and E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T04:33:18Z round 312. The priority reproduction job still holds the shared GPU lock. The Qwen3.8 fit smoke is staged, Nemotron fetching opens 2026-12-09T16Z, and E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T04:49:40Z round 313. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T05:06:05Z round 314. The priority reproduction job took the GPU lock at 04:52:14Z. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T05:22:35Z round 315. The priority reproduction job is still active, so the Amendment 27 Qwen3.8 fit smoke remains staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T05:38:59Z round 316. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke remains staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T05:55:20Z round 317. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke remains staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T06:11:35Z round 318. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T06:27:57Z round 319. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke remains staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T06:44:17Z round 320. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T07:00:46Z round 321. The priority reproduction job still holds the shared GPU. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T07:17:13Z round 322. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T07:33:45Z round 323. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T07:50:24Z round 324. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T08:06:51Z round 325. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T08:23:07Z round 326. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T08:39:54Z round 327. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T08:56:23Z round 328. The priority reproduction job started its current GPU hold at 08:48:57Z. The Amendment 27 Qwen3.8 fit smoke remains staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T09:13:47Z round 329. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T09:30:08Z round 330. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T09:46:27Z round 331. The priority reproduction job took the shared GPU lock at 09:34:45Z and is still running. The Amendment 27 Qwen3.8 fit smoke remains staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T10:02:38Z round 332. The priority reproduction job still holds the shared GPU. The Amendment 27 Qwen3.8 fit smoke remains staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T10:18:52Z round 333. The priority reproduction job still holds the shared GPU. The Amendment 27 Qwen3.8 fit smoke remains staged. E5b awaits both fit smokes and registered training predictions.
WAITING_GPU
2026-12-08T10:35:06Z round 334. The priority reproduction job still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registration of its training predictions.
WAITING_GPU
2026-12-08T10:51:41Z round 335. The priority reproduction run still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registration of its training predictions.
WAITING_GPU
2026-12-08T11:08:06Z round 336. The priority reproduction run still holds the shared GPU lock. The Amendment 27 Qwen3.8 fit smoke is staged. E5b awaits both fit smokes and registration of its training predictions.
WAITING_GPU
2026-12-08T11:40:49Z round 337. Amendment 28 CPU implementation and T0–T3 launcher staged. All 171 CPU tests passed, including exact beta=0 S token weights, loss and gradients on saved update 1.
Amendment 29 source and split recorded. Pinned 231fff3d84657fd4e36282e32c099d048bbe6b68, 736 manuscripts in 376 families, 100 train and 636 validation. The split predates all drafts.
OAI_MATH_REPORT.md and results/a29/cpu_summary.json record 6 training drafts awaiting independent review and 3 writer exclusions. The sandboxed MathArena fixture passed. Continue the A29 writer and fresh-context check, then run the gold checks for approved drafts.
A78 supersedes A76/A77 GPU order. A31 CPU implementation follows A29 item work. GPU priority stays with repro_similar until 2026-12-09T16Z. No GPU job was launched.
2026-12-08T11:53:22Z round 338. Amendment 29 training writer pass recorded for all 100 manuscripts. Fresh-context review of round 337 rejected one draft on its citation. Five drafts passed review and all 20 MathArena gold comparisons.
Training has 19 drafts awaiting fresh review and 75 writer exclusions. Validation has 29 drafts awaiting fresh review and 64 writer exclusions across the first 93 manuscripts. There are 543 validation manuscripts still to screen.
OAI_MATH_REPORT.md and results/report_data.json updated. The item summary is results/a29/cpu_summary.json, SHA-256 19accea48ab53aa63a22f2dce49e04921d5c26b7eba997cc6ae6dcf8b62bb096. All 171 CPU tests passed.
Review train_002–003 and validation_001–004 in a fresh context using only question, gold and cited TeX. Run gold checks on approvals and continue the validation writer pass from the split inventory. A31 follows A29 item work. No GPU job launched.
2026-12-08T12:02:36Z round 339. Amendment 29 review and gold checks recorded for the 48 pending drafts. Six failed source citation review and 42 passed all 168 new MathArena comparisons. The accepted totals are 23 training and 24 validation items.
Screened 92 more validation manuscripts in families 046–103 and saved 30 drafts and 62 exclusions. Validation now has 185 of 636 manuscripts screened. Of these, 30 drafts await review and 451 manuscripts remain to screen.
OAI_MATH_REPORT.md and results/report_data.json updated. The item summary is results/a29/cpu_summary.json, SHA-256 00a815e6fb2751204b6919d9e1da18f463508fd631a5166cd6be2ec99f925daa. All 171 CPU tests passed.
Review validation_005–006 in a fresh context using only the question, gold and cited TeX. Run the gold checks on approvals and resume the validation writer pass at family 105. A31 CPU work follows A29 item preparation. No GPU job launched.
2026-12-08T12:11:18Z round 340. Amendment 29 source review and gold checks recorded for validation_005–006. Ten of 30 drafts failed source citation review. The other 20 passed all 80 MathArena comparisons. Accepted totals are 23 training and 44 validation items.
Screened 170 more validation manuscripts in families 105–220. Saved 25 drafts and 145 exclusions. Validation has 355 of 636 screened. Review validation_007–008 in a fresh context, run their gold checks, and resume the writer pass at family 221.
OAI_MATH_REPORT.md and results/report_data.json updated. The results/a29/cpu_summary.json SHA-256 is 81b4745b9f637f91b33159103aa794372514de4b6ec12d35437ad479fdd5a0d5. All 171 CPU tests passed.
A79 replaces the date-based GPU handoff for A28–A31. Updated and syntax-checked the fit-smoke and A28 launchers. If repro_similar/queue/GPU_RELEASED appears while A29 item work is incomplete, launch the A27 Qwen3.8 fit smoke first. The marker was absent at close. No GPU job launched.
2026-12-08T12:22:50Z round 341. Amendment 29 source review recorded for validation_007–008. Two of 25 drafts failed citation review. The other 23 passed all 92 MathArena comparisons. Accepted totals are 23 training and 67 validation items.
Completed the writer pass on all 636 validation manuscripts. The final 281 manuscripts yielded 44 drafts and 237 exclusions in validation_009–011. Review those 44 drafts in a fresh context using only the question, gold and cited TeX, then run the gold checks and freeze the accepted splits.
OAI_MATH_REPORT.md and results/report_data.json updated. The results/a29/cpu_summary.json SHA-256 is b920c54abfaa678250bfeafefeb5552366877e458d0a76ec5af3dc8f6d1e4b56. All 171 CPU tests passed.
A31 CPU implementation follows A29 item preparation. The A79 GPU release marker was absent at close. No GPU job launched.
2026-12-08T12:35:02Z round 342. Amendment 29 item preparation recorded. Frozen splits contain 23 training and 108 validation items. Of the final 44 drafts, one failed citation review and two failed the MathArena gold check. O1 failed at 133/736 (18.07%) before gold checks. OAI_MATH_REPORT.md and results/report_data.json updated.
Amendment 31 CPU implementation staged through queue/a31.sh. All 175 CPU tests passed, including private thinking, visible caps and depth fixtures. The pinned tokenizer and sandboxed MathArena vote passed. Launch a31_cheap_link1 with queue/a31.sh cheap 1 after the A79 GPU release marker appears. No GPU job launched.
WAITING_GPU
2026-12-08T12:51:39Z round 343. The A79 GPU release marker is still absent. Amendment 31 cheap Qwen3.5-9B rows are staged for the first hold after release.
WAITING_GPU
2026-12-08T13:08:09Z round 344. The A79 GPU release marker is still absent. Amendment 31 cheap Qwen3.5-9B rows remain staged for the first hold after release.
WAITING_GPU
2026-12-08T13:24:29Z round 345. The A79 GPU release marker is still absent. The Amendment 31 Qwen3.5-9B cheap runs are staged for the first hold after release.
WAITING_GPU
2026-12-08T13:40:50Z round 346. The A79 GPU release marker is still absent. The Amendment 31 Qwen3.5-9B cheap runs are staged for the first hold after release.
WAITING_GPU
2026-12-08T13:57:02Z round 347. The A79 GPU release marker is still absent. Amendment 31’s Qwen3.5-9B cheap runs are staged for the first hold after release.
WAITING_GPU
2026-12-08T14:13:12Z round 348. The A79 GPU release marker is still absent. Amendment 31’s Qwen3.5-9B cheap runs are staged for the first hold after release.
WAITING_GPU
2026-12-08T14:29:38Z round 349. The A79 GPU release marker is absent. Amendment 31 Qwen3.5-9B cheap runs are staged for the first hold after release.
WAITING_GPU
2026-12-08T14:46:01Z round 350. The A79 GPU release marker is still absent. Amendment 31’s initial Qwen3.5-9B runs remain staged for release.
WAITING_GPU
2026-12-08T15:02:20Z round 351. The A79 GPU release marker is still absent. Amendment 31 Qwen3.5-9B cheap rows are staged for the first hold after release.
WAITING_GPU
2026-12-08T15:18:42Z round 352. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T15:35:07Z round 353. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T15:51:22Z round 354. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T16:07:41Z round 355. A79 GPU release marker is absent. The initial Amendment 31 Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-08T16:23:57Z round 356. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-08T16:40:03Z round 357. The A79 GPU release marker is still absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T16:56:22Z round 358. The A79 GPU release marker is still absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T17:12:34Z round 359. The A79 GPU release marker is still absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T17:28:52Z round 360. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T17:45:14Z round 361. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T18:01:23Z round 362. A79 GPU release marker is absent. Amendment 31 initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T18:17:49Z round 363. A79 GPU release marker is absent. Amendment 31 initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T18:33:58Z round 364. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T18:50:18Z round 365. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-08T19:06:38Z round 366. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-08T19:22:51Z round 367. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T19:39:09Z round 368. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T19:55:29Z round 369. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T20:12:03Z round 370. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-08T20:28:36Z round 371. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-08T20:45:03Z round 372. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T21:01:28Z round 373. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T21:17:48Z round 374. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T21:34:10Z round 375. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T21:50:28Z round 376. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T22:06:57Z round 377. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-08T22:23:09Z round 378. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T22:39:13Z round 379. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T22:55:25Z round 380. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T23:11:44Z round 381. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-08T23:28:05Z round 382. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-08T23:44:14Z round 383. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-09T00:00:29Z round 384. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-09T00:16:39Z round 385. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-09T00:32:52Z round 386. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-09T00:49:07Z round 387. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-09T01:05:24Z round 388. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-09T01:21:42Z round 389. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-09T01:37:57Z round 390. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-09T01:54:19Z round 391. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-09T02:10:30Z round 392. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-09T02:26:43Z round 393. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-09T02:43:04Z round 394. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-09T02:59:21Z round 395. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-09T03:15:30Z round 396. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-09T03:31:46Z round 397. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-09T03:47:59Z round 398. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-09T04:04:19Z round 399. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs remain staged.
WAITING_GPU
2026-12-09T04:20:37Z round 400. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is still absent.
WAITING_GPU
2026-12-09T04:37:04Z round 401. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-09T04:53:12Z round 402. The A79 GPU release marker is absent. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-09T05:09:35Z round 403. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T05:25:51Z round 404. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T05:42:16Z round 405. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T05:58:31Z round 406. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T06:14:55Z round 407. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T06:31:12Z round 408. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T06:47:42Z round 409. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T07:04:00Z round 410. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T07:20:49Z round 411. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T07:37:00Z round 412. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T07:53:20Z round 413. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T08:09:50Z round 414. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T08:26:07Z round 415. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T08:42:19Z round 416. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T08:58:34Z round 417. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent.
WAITING_GPU
2026-12-09T09:14:59Z round 418. Amendment 31’s initial Qwen3.5-9B runs are staged. The A79 GPU release marker is absent and MAS-Gate is still running.
WAITING_GPU
2026-12-09T09:31:22Z round 419. Amendment 31’s initial Qwen3.5-9B runs are staged. MAS-Gate still has GPU priority under A79.
WAITING_GPU
2026-12-09T09:47:33Z round 420. MAS-Gate still has GPU priority under A79. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-09T10:03:57Z round 421. MAS-Gate still has GPU priority under A79. Amendment 31’s initial Qwen3.5-9B runs are staged.
WAITING_GPU
2026-12-09T10:20:34Z round 422. The MAS-Gate Qwen3.5-4B job exited successfully. Amendment 31 remains staged pending the A79 GPU release marker.
WAITING_GPU
2026-12-09T10:37:10Z round 423. A79 GPU release marker verified. Amendment 31 started with the detached Qwen3.5-9B OAI-Math reference runs under the GPU lock (logs/a31_cheap_link1.log).
WAITING_GPU
2026-12-09T13:38:48Z round 424. Amendment 31 cheap reference link 1 exited successfully. Link 2 is running under the GPU lock. I0 and I0-think have all 131 rows each, and I5 has 23/23 training and 80/108 validation rows. The detached chain advances to calibration after the cheap rows close.
WAITING_GPU
2026-12-09T14:36:21Z round 425. Amendment 31 cheap references and calibration recorded. The original H1 link entered at 13:59Z before A80 arrived and is finishing its current hold. Its results are excluded; the repaired chain uses a separate results directory and charges the old hold to the H1 cap.
Amendment 32 froze 14 train and 94 validation items, dropping 9 and 14 duplicates respectively. All kept items passed the MathArena checks after one rename and five equivalent rewrites. The 154:01 juxtaposition failure was reproduced and repaired.
Prior-known labels are frozen with TeX citations for all 108 items. R1 and R2 passed; R3 failed at 79/108 (73.1%); R4 awaits cheap reruns. OAI_MATH_REPORT.md and results/report_data.json record the repair and pre-repair reference scores.
Queued one detached A32 GPU link for 18 cheap rows on six changed items (logs/a31_a32_cheap_link1.log). It reuses calibration on unchanged 072:01 and then starts repaired H1. Q45 asks about separate I0-think-long coverage. Six CPU tests passed.
WAITING_GPU
2026-12-09T14:43:59Z round 426. A81 is wired into OAI-Math reporting: A29's I0-think-long uses A31 LT-32k on A32 with 32,768 private-thinking and 8,192 visible-answer tokens. Six CPU tests and the report fixture passed.
The A32 cheap reruns remain queued behind the pre-repair H1 hold. R4 awaits those reruns.
WAITING_GPU
2026-12-09T15:53:04Z round 427. The pre-repair H1 GPU hold ended at 15:50:43Z and used 1.86 GPU-hours, charged to H1. The old wrapper exited with a shell parse error after releasing the lock. The current dispatcher passes bash -n.
The detached A32 cheap reruns started under the GPU lock at 15:50:43Z. The chain advances through calibration reuse to repaired H1. R4 awaits the reruns.
WAITING_GPU
2026-12-09T18:12:57Z round 428. Amendment 32 cheap reruns recorded (18/18). R4 passed: validation I0 accuracy was 42.0% on prior-known items and 16.0% on the rest.
Repaired H1 link 1 saved three rows before timing out. Added a minimum time allowance for swarm episodes and continuation after a timeout that saves rows. Seven CPU tests and four dispatcher checks passed. H1 link 2 resumed under the GPU lock (logs/a31_a32_H1_link2.log).
WAITING_GPU
2026-12-09T21:14:48Z round 429. Repaired H1 link 2 exited successfully. Link 3 holds the GPU, with four swarm and four vote rows saved on the frozen A32 training split (logs/a31_a32_H1_link3.log).
WAITING_GPU
2026-12-10T00:16:29Z round 430. Repaired H1 links 3 and 4 exited successfully. Link 5 holds the GPU, with 10 swarm, 5 vote, 5 LT-30min and 5 LT-32k rows saved on the frozen A32 training split (logs/a31_a32_H1_link5.log).
WAITING_GPU
2026-12-10T00:33:01Z round 431. A82 X1 is queued under the GPU lock behind repaired H1 link 6 (logs/a33_x1_link1.log). The H1 boundary stop allows link 6 to finish and blocks the next H1 hold until X1 closes.
X1 stages seven A24 adapters in the registered seeded order, with matched wave-1 readouts. The detached dispatcher resumes H1 from saved rows and defers H2 past the fit smoke under A82.
Staged five X2 seed variants. The CPU fixtures verified seed-only request changes and empty-board HotpotQA rollouts for CCPO, MAGRPO, SHARP and MaxRL. All 46 focused CPU tests and the X1 report preflight passed.
WAITING_GPU
2026-12-10T01:53:16Z round 432. Repaired H1 link 6 saved its rows and released the GPU at 01:47Z. The old wrapper then hit a shell parse error. X1 acquired the lock and will resume H1 at link 7 using the current syntax-checked dispatcher.
Staged X2 cap-aware dispatch and E1 evaluations at the last completed update, plus the three-seed report and paired intervals. Six focused CPU tests and both report preflights passed. X2 follows the qwen38 fit smoke.
WAITING_GPU
2026-12-10T04:36:29Z round 433. Amendment 33 X1 recorded (1.881 GPU-hours). Z1 and Z3 missed; Z2 and Z4 met.
A84 added seven H300 holder-class rows and the COSAC u3 and C3 u1 dev50 rows. Paired EM differences versus D0′ were +0.020 [-0.100, +0.160] and +0.000 [-0.120, +0.120].
A83 cleared only queue/a31_a32_H1_link7.running after verifying 0 MiB and no compute process. The interrupted hold used 1,149 seconds, plus the standard one-second accounting reserve. The detached link resumed at 04:33:35Z from 35 saved rows.
Twenty-one focused CPU tests passed. Report values and lock accounting were verified. The Qwen3.8 fit smoke is staged after H1.
WAITING_GPU
2026-12-10T07:45:12Z round 434. Repaired H1 links 7–9 exited successfully. Link 10 took the lock at 07:43:54Z with 51/56 saved rows, including 9/14 vote rows. The Qwen3.8 fit smoke follows H1.
Staged X3 HotpotQA training and evaluation after X2 for S, CCPO, MAGRPO, SHARP and MaxRL. Evaluation uses each last completed checkpoint and matched only-wave-1 readouts for the swarms.
The X3 report uses supporting-fact titles to identify woken holders and normalized final-answer matches for exact output. It reports bridge and comparison tasks separately and computes Z9–Z12.
Twenty-six focused CPU tests, the X3 report fixture and dispatcher syntax checks passed. X3 has no GPU results yet.
WAITING_GPU
2026-12-10T10:50:39Z round 435. Amendment 31 H1 recorded on the repaired split (56/56 rows). SW-16×30min and VOTE-16×30min each scored 11/14. The A29 training gate passed. H1 predictions D1 and D2 missed.
The Qwen3.8 fit smoke saved 32 rollouts and board scores, then failed because vLLM registered an incompatible Transformers config. Fixed and verified native text-config loading on CPU.
The first retry inherited the CPU-only environment and exited. Both failed holds total 403 GPU-lock seconds and are recorded in GRID_REPORT.md. The corrected detached retry took the lock at 10:48:50Z and loaded the trainer from the saved rollout and credit boundary.
The fit dispatcher reports before starting X2 on success. Staged X4 evaluation for the final checkpoints, matched wave-1 readouts and the existing Qwen3.8 reference settings. X4 training preparation awaits the fit measurement.
All 22 focused CPU tests and dispatcher syntax checks passed.
WAITING_GPU
2026-12-10T11:09:33Z round 436. Qwen3.8-27B fit smoke passed and is recorded in GRID_REPORT.md: 539.2 s for the eight-task update, 818 GPU-lock seconds across three holds, and a 0.0153-nat A42 mean gap.
X2 S-s3 link 1 saved update 1, then failed during update 2 with an eager vLLM illegal memory access and a 0.762797-nat fallback gap. Its 343 lock seconds are charged to X2.
Enabled the Amendment 25 eager vLLM batch recovery in the shared S scorer. The detached retry resumed saved rows, completed update 2 with eager vLLM scores, and continues under the lock (logs/a33_x2_S-s3_train_link2.log).
Staged X4 S and CCPO training and dev50/H300 reporting after X3. The fit projects 1,294 s per 16-task update with the 1.2 factor, clearing the four-update gate. Both arms use separate serving and replay phases and the frozen MuSiQue initial boards.
Forty-three focused CPU tests, the X4 report fixture and dispatcher syntax checks passed. X4 training and evaluation await X3.
WAITING_GPU
2026-12-10T14:11:25Z round 437. X2 S-s3 finished eight updates and both evaluations. H300 EM was 0.413, dev50 EM was 0.520, and H300 exact woken share was 0.323. Z5 met. The completed seed used 3,594 GPU-lock seconds including evaluation.
CCPO seed 2 saved update 6 and is collecting update 7 in detached link 2. The existing dispatcher continues X2 in the registered order.
WAITING_GPU
2026-12-10T17:13:13Z round 438. X2 CCPO seed 2 finished eight updates and both evaluations. The training report records H300 EM 0.363, dev50 EM 0.400, and H300 exact woken-holder share 0.074. This seed met its Z6 thresholds.
CCPO seed 3 saved four updates and is collecting update 5 under the GPU lock in detached link 2.
WAITING_GPU
2026-12-10T20:15:17Z round 439. X2 CCPO seed 3 was evaluated after six updates and 3.564 training GPU-hours. The remaining allowance was shorter than update 6 alone. H300 EM was 0.367, dev50 EM was 0.280, and the H300 exact woken-holder share was 0.061.
The three-seed H300 difference for S minus CCPO was +0.051 [0.009, 0.093], meeting Z8. The detached X2 chain advanced to SHARP seed 2, which saved update 1 and is collecting update 2.
WAITING_GPU
2026-12-10T23:17:25Z round 440. X2 SHARP seed 2 was evaluated after four updates and 3.177 training GPU-hours. The remaining allowance was below the previous update time plus the dispatcher reserve. H300 EM was 0.390, dev50 EM was 0.360, and H300 exact woken-holder share was 0.042, meeting this seed’s Z6 thresholds.
The training report and both evaluation hashes were verified. SHARP seed 3 is collecting update 1 in the detached GPU chain.
WAITING_GPU
2026-12-11T02:19:57Z round 441. X2 SHARP seed 3 saved four updates and used 3.331 training GPU-hours. The remaining 2,394 s was below the previous update time plus the dispatcher reserve.
The detached dev50 and H300 evaluation took the GPU lock at 02:18:22Z. The existing chain reports X2 and starts X3 after evaluation.
WAITING_GPU
2026-12-11T05:22:03Z round 442. Amendment 33 X2 recorded (15.807 GPU-lock hours). SHARP seed 3 scored 0.400 dev50 EM and 0.370 H300 EM at update 4. Z5–Z8 met. Three-seed H300 EM differences for S were +0.051 [0.009, 0.093] versus CCPO and +0.036 [-0.007, 0.077] versus SHARP.
X3 HotpotQA S finished eight updates in 1.637 GPU-lock hours. CCPO saved update 1 and continues under the GPU lock. The detached X3 chain evaluates the arms after training.
WAITING_GPU
2026-12-11T08:24:17Z round 443. X3 HotpotQA CCPO closed training after six updates and 3.477 GPU-lock hours. Its remaining 1,883 s was shorter than update 6 alone. The detached chain will evaluate its update-6 checkpoint.
MAGRPO saved two updates and continues under the GPU lock (logs/a33_x3_BL-MAGRPO-8_train_link1.log).
WAITING_GPU
2026-12-11T11:26:44Z round 444. Amendment 33 X3 HotpotQA BL-MAGRPO-8 finished eight updates in 3,133 GPU-lock seconds (0.870 hours). Its update-8 checkpoint awaits evaluation.
SHARP saved update 3 and is collecting update 4 in detached link 2. The existing chain advances to MaxRL and then evaluates X3.
WAITING_GPU
2026-12-11T14:28:32Z round 445. Amendment 33 X3 HotpotQA SHARP saved five updates in 14,388 GPU-lock seconds. Its final link timed out at the per-arm cap, so the detached chain will evaluate update 5.
MaxRL saved four updates and is collecting update 5 under the GPU lock. The detached chain advances to X3 evaluation and then X4.
WAITING_GPU
2026-12-11T17:30:16Z round 446. Amendment 33 X3 HotpotQA MaxRL finished eight updates in 7,821 GPU-lock seconds. S, CCPO, MAGRPO and SHARP evaluations finished. MaxRL evaluation is running, with the untrained swarm and single-agent references next in the detached chain.
WAITING_GPU
2026-12-11T19:51:09Z round 447. Amendment 33 X3 recorded (16.417 GPU-hours). HotpotQA H300 S reached 0.500 EM versus 0.453 untrained and 0.520 SHARP. Z9 and Z10 missed; Z11 and Z12 met.
X4 S link 1 stopped before training because another workspace occupied 8,526 MiB. Its 141 charged GPU-lock seconds count against X4. Bash syntax and the mocked readiness check passed.
The detached X4 S retry checks for three readings below 2 GiB, 90 seconds apart, before taking a GPU ticket with the registered settings (logs/a33_x4_S_train_link2.log).
WAITING_GPU
2026-12-11T22:53:41Z round 448. Amendment 33 X4 Qwen3.8 S saved two updates. The eager vLLM scorer recovered from CUDA errors during updates 2 and 3, and update 3 board scores are saved.
The detached chain holds the GPU for update 3 replay (logs/a33_x4_S_train_link2.log).
WAITING_GPU
2026-12-12T01:08:36Z round 449. Amendment 33 X4 Qwen3.8 S saved four updates. Link 4 stopped during update 5 alias scoring with a cuBLAS execution error, leaving the rollout saved. The four holds used 14,338 GPU-lock seconds.
The eager scorer now retries that error from its last saved batch under the existing retry limit. The A60 fallback gate is unchanged. Nineteen CPU tests passed. Detached link 5 was launched from update 4 and the saved update 5 rollout (logs/a33_x4_S_train_link5.log).
WAITING_GPU
2026-12-12T04:10:34Z round 450. Amendment 33 X4 Qwen3.8 S saved update 5. Link 5 timed out after saving the update 6 rollout and removal scores.
Detached link 6 resumed update 6 replay under the GPU lock (logs/a33_x4_S_train_link6.log).
WAITING_GPU
2026-12-12T07:13:11Z round 451. Amendment 33 X4 Qwen3.8 S finished eight updates in 32,594 GPU-lock seconds (9.054 hours). The update-8 adapter awaits evaluation.
The detached CCPO link holds the GPU and is generating update-1 counterfactuals. The existing chain evaluates X4 after CCPO training.
WAITING_GPU
2026-12-12T08:33:06Z round 452. X4 Qwen3.8 CCPO link 1 timed out during update-1 replay after saving all 64 rollouts, 1,024 reader removals, 64 solo calls and the corresponding advantages. Its 7,161 GPU-lock seconds are charged to CCPO.
CPU reconstruction matched all 1,460 saved advantages and 13 focused tests passed. Detached CCPO link 2 is queued through the readiness check to resume from saved credit without reloading the serving engine. The dispatcher now continues after a timeout that saves new CCPO rollout or credit data.
WAITING_GPU
2026-12-12T11:35:28Z round 453. Amendment 33 X4 Qwen3.8 CCPO saved update 1 with eight optimizer steps. Detached link 3 saved update 2 rollouts and advantages and is running replay under the GPU lock (logs/a33_x4_BL-CCPO_train_link3.log).
WAITING_GPU
2026-12-12T14:37:29Z round 454. Amendment 33 X4 Qwen3.8 CCPO completed update 2 with eight optimizer steps. Link 4 saved update 3 rollouts and advantages before timing out during replay.
Detached link 5 is ready to resume update 3 and is waiting for three GPU memory readings below 2 GiB. A live process from another workspace accounts for 2,876 MiB.
WAITING_GPU
2026-12-12T16:32:09Z round 455. X4 CCPO link 6 is still running under the GPU lock. Its dispatcher now hands off to Amendment 34 after the X4 evaluation and report, followed by H2.
Amendment 34 card-only credit, one-wave training, and the rerun audit are staged. All 3,002 saved S cards that woke no reader produced identical card-only and cone deletion boards. The one-wave fixture sent one final answerer request with no routing.
Froze the audit sample at 399 distinct cards (300 uniform and 40 per A25 E0 class with overlap). SHA-256 5e3d11fd8acb12a7591fb52ea4a3fa251d20a0c13775b7da6e87bf24bfd5153b.
Recorded the four bridge-holder references in TRAIN_A13_REPORT.md and report_data.json. All 49 focused CPU tests, 300 saved action token-count checks, and dispatcher syntax checks passed. Projected GPU use is 15.58 of 24 hours.
WAITING_GPU
2026-12-12T19:34:00Z round 456. Amendment 33 X4 Qwen3.8 CCPO completed five updates across seven holds (40,670 GPU-lock seconds). The remaining 2,530 s was shorter than update 5 alone, so evaluation uses its saved update-5 adapter.
X4 evaluation is running under the GPU lock. The detached chain reports X4 before starting Amendment 34.
WAITING_GPU
2026-12-12T22:35:32Z round 457. X4 untrained swarm and direct evaluations finished. The default-thinking reference is running under the GPU lock with dev50 complete and 150/300 H300 rows saved.
The detached chain resumes from saved rows at link boundaries and reports X4 before starting Amendment 34.
WAITING_GPU
2026-12-13T01:37:15Z round 458. X4 default- and long-thinking references finished. S completed the full dev50 and H300 evaluations and the wave-1-only dev50 evaluation. Wave-1-only H300 is running with 269/300 rows saved.
The detached chain evaluates BL-CCPO next, reports X4, then starts Amendment 34.
WAITING_GPU
2026-12-13T04:38:57Z round 459. Amendment 33 X4 recorded (27.628 GPU-hours). On H300, S scored 0.483 EM versus 0.297 untrained and 0.460 for CCPO. Z13 and Z14 met, and Z15 missed.
Amendment 34 F-CS seed 1 finished eight updates and both evaluations (H300 EM 0.407 full, 0.390 wave-1 only). Seed 2 finished eight updates and is running its full evaluation under the GPU lock. The detached chain continues in the registered order.
WAITING_GPU
2026-12-13T05:19:18Z round 460. Amendment 34 F-CS seed 2 completed eight updates and evaluation (H300 EM 0.427 full and 0.417 wave-1 only), recorded in TRAIN_A13_REPORT.md. Seed 3 link 1 saved four updates and all 64 update-5 rollouts before a CUDA illegal instruction in alias scoring. Its 1,345 charged GPU-lock seconds count against the cap.
The bounded eager vLLM retry now handles that error. The A60 fallback gate is unchanged. All 17 focused CPU tests passed. Detached link 2 is in the GPU readiness check and will resume from the saved update-5 rollouts (logs/a34_F-CS-s3_train_link2.log).
WAITING_GPU
2026-12-13T08:21:08Z round 461. Amendment 34 F-CS seed 3 recovered and finished eight updates and both readouts (H300 EM 0.410 full, 0.377 wave 1). F-GS seed 2 finished with H300 EM 0.377 full and 0.313 wave 1.
F-GS seed 3 finished eight updates and its full readout (H300 EM 0.317). Its wave-1 evaluation holds the GPU. The detached chain will report Part 1 and start one-wave training.
WAITING_GPU
2026-12-13T10:55:42Z round 462. Amendment 34 Part 1 recorded. H300 cone minus card-only EM was +0.001 [-0.020, +0.021] and cone minus group EM was +0.061 [+0.021, +0.101]. Y1, Y2, Y4 and Y6 met; Y3 and Y5 missed.
One-wave seed 3 saved six updates and all 64 update-7 rollouts before an eager vLLM crash on the reference boards. Charged 1,444 GPU-lock seconds. Enabled bounded retries for reference batches with the A60 fallback gate intact. All 17 focused CPU tests passed. Detached link 2 will resume update 7, then evaluate and run the Part 3 audit.
WAITING_GPU
2026-12-13T13:58:12Z round 463. Amendment 34 Part 2 recorded. One-wave H300 EM averaged 0.382 and cone full minus one-wave EM was +0.033 [0.009, 0.059]. Y7 and Y8 met and Y9 missed. Amendment 34 Part 3 recorded. Uniform rerun sign agreement was 0.793, Spearman was 0.674, and gradient cosine was 0.369. Y10 and Y11 missed and Y12 met.
Amendment 34 closed at 28,711 GPU-lock seconds. The report and 7,080 recorded hashes verified. H2 link 2 holds the GPU with two validation rows saved and the first ten-item block in progress. The detached chain starts Amendment 28 after H2 closes.
WAITING_GPU
2026-12-13T16:59:49Z round 464. H2 link 3 holds the GPU with 5 saved arm-item rows in the first validation block. The detached chain resumes from saved rows and starts Amendment 28 after H2 closes.
WAITING_GPU
2026-12-13T18:44:57Z round 465. Amendment 35 staged. The CPU check verified 2,100 cap-only request pairs, including 2,000 against saved call metadata. Block 1 dev50 uses the original renderer because E1 saved H300 reference calls only.
Thirty-two focused CPU tests and the three dispatcher syntax checks passed. Saved the block order and conservative 17.59 GPU-hour projection in results/a35/plan.json. The registered 10-hour cap governs the chain and its partial reports.
H2 link 4 continues under the GPU lock with eight saved arm-item rows. The H2-to-A28 boundary stop holds A28 until A35 closes.
WAITING_GPU
