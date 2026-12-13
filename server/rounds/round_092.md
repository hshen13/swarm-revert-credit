Gemma Stage D ran out of GPU memory during replay before its first optimizer step. I reduced the replay microbatch size and queued a retry using all 64 saved rollouts. All 20 focused CPU tests passed. GPU verification is pending.

The detached chain runs O, GT, and SF before pilot part 21. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.