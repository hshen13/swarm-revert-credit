Qwen completed both T1 smoke updates. The reloaded adapter scored **3/16 exact match**. Maximum sampling-to-training log-probability differences were **1.37** and **1.59**, beyond the PPO clip range. Q20 asks whether to run a targeted replay check. [Questions](/workspace/arr_swarm/QUESTIONS.md)

Merge speculation reduced median throughput from **203.1 to 141.3 tok/s**, with **54/150** identical outputs. Shared-prefix attention matched **160/160** FP32 and **157/160** BF16 next-token predictions. Report hashes and all 16 CPU tests passed verification. [Smoke report](/workspace/arr_swarm/SMOKE_V2_REPORT.md)

Gemma-4-12B attention smoke is running. Pilot part 11 remains staged, and [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.