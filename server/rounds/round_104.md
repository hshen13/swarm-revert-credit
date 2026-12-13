Qwen Arm B finished all eight updates. It scored **21/50 exact match at 1.478 seconds per task**, meeting the time target and missing the accuracy target. It trailed Arm P by 6 percentage points (paired 95% CI −22 to +10). G-1 passed, and G-2 through G-4 failed. [Training report](/workspace/arr_swarm/TRAIN_A13_REPORT.md)

The unchanged replay check matched boards in 2/8 cases and final answers in 5/8. The check batched eight tasks, while the original evaluation ran one at a time.

I stopped an unintended duplicate Qwen T2 variance hold and charged its 132 GPU seconds to the cap. The detached recovery resumed from 13 saved tasks within the remaining allocation. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.