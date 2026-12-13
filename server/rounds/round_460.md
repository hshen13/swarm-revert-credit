Amendment 34 F-CS seed 2 finished eight updates. H300 exact match was 42.7% with all waves and 41.7% with wave 1 only. [Training report](/workspace/arr_swarm/TRAIN_A13_REPORT.md:1372)

Seed 3 hit a CUDA illegal instruction after saving four updates and all 64 update-5 rollouts. The failed run counted 1,345 GPU-lock seconds toward the cap. I extended the bounded retry to handle this error, and all 17 focused CPU tests passed. The detached retry will reuse the saved rollouts after the GPU readiness checks. [Retry log](/workspace/arr_swarm/logs/a34_F-CS-s3_train_link2.log)

[STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.