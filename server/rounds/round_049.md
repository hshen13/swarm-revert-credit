Qwen I7 at width 16 scored **11/50 exact matches in 2.93 s median**, compared with **23/50 in 4.82 s** for the default one-agent reference. It passed the latency criterion and failed the hop-coverage and accuracy criteria. [Smoke v3 report](/workspace/arr_swarm/SMOKE_V3_REPORT.md)

Implemented and staged the Amendment 09a grid. All 16 swarm CPU tests passed, and CPU replay reproduced all 200 saved Qwen I7 tasks exactly.

The detached chain continues through the Qwen long-thinking reference, Gemma smoke, both 09a grid jobs, matched timing, and pilot part 11. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.