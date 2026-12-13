Qwen’s width-16 LiveCodeBench swarm passed **3/8 tasks** versus **4/8** for the one-agent reference. Across three repeats, the swarm took 1.08× as long at the median. [Verified smoke report](/workspace/arr_swarm/SMOKE_V2_REPORT.md)

The first ArXivMath training update ran out of GPU memory after saving its rollouts. I enabled gradient checkpointing, verified token log-probability and gradient parity on a small CPU model, and staged a retry from the saved batch. GPU verification is pending.

T4 training holds the GPU lock. Pilot part 11 remains staged, and [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.