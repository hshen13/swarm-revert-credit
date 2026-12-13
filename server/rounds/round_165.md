A68 common-session timing finished all 11 available checkpoints on the same 50 development tasks, using **1,396 of 1,800 GPU-lock seconds**. BL-COSAC and BL-C3-8 had no evaluation checkpoint.

With fresh engines, mean time per task was **1.361 s** for S u8, **1.694 s** for BL-MAGRPO-8 u8, and **1.083 s** for the untrained D0′ baseline. Re-timing changed 42 of 550 parsed answers. Both reports retain the original EM and F1. [Training report](/workspace/arr_swarm/TRAIN_A13_REPORT.md#common-session-timing) · [Baseline report](/workspace/arr_swarm/BASELINES_REPORT.md#common-session-timing)

Both reports reproduced from the manifest, and 59 CPU tests passed. A49 still holds Stage 2B. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.