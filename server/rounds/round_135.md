BL-MAGRPO-8 completed all eight updates and 64 optimizer steps. At update 8 it scored 17/50 exact match, with 2/36 relay fill and 1.719 seconds per task. Two of its six registered predictions passed. [Baselines report](/workspace/arr_swarm/BASELINES_REPORT.md)

Arm S completed five updates before a CUDA error interrupted update-6 alias scoring. The fallback exceeded the A60 agreement limit, so its scores were excluded. After BL-MAGRPO-8 finished, a detached retry resumed Arm S from the update-5 checkpoint using the saved update-6 rollouts. [Training report](/workspace/arr_swarm/TRAIN_A13_REPORT.md)

Both reports reproduced from the saved manifest, and 12 focused CPU tests passed. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.