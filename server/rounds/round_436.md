The Qwen3.8-27B fit smoke passed. Its eight-task update took 539 seconds, and the projection cleared X4’s training gate. S and CCPO are staged to run after X3. [Grid report](/workspace/arr_swarm/GRID_REPORT.md) · [X4 plan](/workspace/arr_swarm/results/a33/X4/plan.json)

X2’s first hold ended after a vLLM scoring crash and a failed fallback agreement check. The detached retry reused the saved rollouts, completed update 2 with eager vLLM scores, and is still running. The failed hold’s 343 seconds count toward X2’s budget. [Retry log](/workspace/arr_swarm/logs/a33_x2_S-s3_train_link2.log)

All 43 focused CPU tests and the X4 reporting fixture passed. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.