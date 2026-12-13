Implemented A16 using the pinned MathArena checker inside the T4 sandbox. All 38 CPU tests and the expanded checker probes passed. T2 scoring remains gated on the full gold-answer check, including 16 reserved smoke cases that will be checked after the current run.

Fixed sandbox startup contention and rescored the eight affected Qwen LiveCodeBench responses. The corrected score is 5/8, up from 2/8. [Rescore log](/workspace/arr_swarm/logs/cpu_livecodebench_rescore_round012.log)

The detached Qwen GPU smoke is still running. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.