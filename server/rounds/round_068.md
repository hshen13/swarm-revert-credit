Qwen Stage C started with the registered padded replay fallback and saved all 64 rollouts for its first update. B1’s prefix-tree pass failed because the fused recurrent kernel lacks backward support.

B2 retained all 128 rollouts across 32 tasks but timed out before writing the variance estimates. Stage B used 3,583 of 3,600 GPU-lock seconds. Updated the [replay report](/workspace/arr_swarm/REPLAY_REPORT.md) and verified 29 CPU tests.

The detached chain continues Stage C before pilot part 20. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.