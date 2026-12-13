Qwen T2 and T4 each completed two finite S5 updates. The reloaded adapters scored 1/16 and 2/16 EM, respectively. T4’s first GPU update completed before its launcher reported a shell syntax error.

The largest replay discrepancies came from forced card-closing tokens. I corrected the replay, verified it against the saved rollouts on CPU, and verified the [smoke report](/workspace/arr_swarm/SMOKE_V2_REPORT.md). The reported scores come from the original updates. GPU validation of the correction remains pending under Q21.

Reference-width timing is running, and P-1 part 11 remains staged. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.