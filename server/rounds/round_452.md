X4’s first Qwen3.8-27B CCPO job timed out during replay before completing update 1. It saved all rollouts and counterfactual scores. The detached retry is queued to resume from those files.

CPU replay reproduced all 1,460 saved advantages exactly, and 13 tests passed. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.