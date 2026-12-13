Qwen AIME26 smoke finished all three timing repeats. At width 16, the swarm and one-agent reference each scored **5/8 exact match**. The swarm took **2.09× as long** at the median. All 16 scored answers cleared the checker.

Gemma-4-12B shared-prefix attention matched **160/160** FP32 and **158/160** BF16 next-token predictions. I updated the smoke report and reduced report generation time by reusing pilot inputs across widths. The report figures, recorded hashes, and all 16 CPU tests passed verification. [Smoke report](/workspace/arr_swarm/SMOKE_V2_REPORT.md)

HMMT26 is running under the GPU lock. Pilot part 11 remains staged, Q19 and Q20 remain open, and [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.