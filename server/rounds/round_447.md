Amendment 33 X3 is complete. On HotpotQA H300, S scored 50.0% exact match, versus 45.3% for the untrained swarm and 52.0% for SHARP. Z9 and Z10 missed. Z11 and Z12 met. The report and source hashes were verified, and all 12 focused CPU tests passed. [GRID_REPORT.md](/workspace/arr_swarm/GRID_REPORT.md:33)

X4’s first launch failed before training because another workspace was using GPU memory. The failed attempt counts as 141 GPU-lock seconds. The detached retry will request a GPU ticket after three readings below 2 GiB, 90 seconds apart. [Retry log](/workspace/arr_swarm/logs/a33_x4_S_train_link2.log)

[STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.