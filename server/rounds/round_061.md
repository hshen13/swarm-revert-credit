Implemented and CPU-tested the I8 keyed relay and prefix-tree replay. Stage A is staged after pilot part 19, followed by Stage B. GPU measurements, Stage C training, and A6 remain pending. The proposed A3 key fallback and two skipped items are documented in [Q22](/workspace/arr_swarm/QUESTIONS.md).

On SmallMath, Qwen I5 scored 59.5% EM versus 55.8% for I0 and 62.2% for the token-matched vote. On the 212 problems where every vote sample was wrong, I5 solved 18 and I0 solved 6, a paired gain of 5.7 percentage points (95% CI 2.4 to 9.4). [Pilot report](/workspace/arr_swarm/PILOT_REPORT.md)

All 22 CPU tests passed. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.