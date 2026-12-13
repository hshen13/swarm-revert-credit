Round 022 updated the [pilot report](/workspace/arr_swarm/PILOT_REPORT.md). Qwen3.5-9B scored 16.5% exact match on 200 ArXivMath development problems. At the 8,192-token cap, 44.5% of responses were cut. The checker recorded zero timeouts, crashes, or kills.

MuSiQue I3 and I4 exceeded the 5% turn-cut threshold. The detached chain now includes higher-cap retries before the engine ladder. All 16 CPU tests passed, and GPU verification is pending.

The ArXivMath pilot is still running. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.