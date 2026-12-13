Arm L stopped at update 4 after its mean evaluation time reached 1.657 s/task, above the 1.64 s limit. It scored 16/50 exact match and 0.418 F1. All 256 boards were scored with eager vLLM. Update 8 remains unmeasured. [Training report](/workspace/arr_swarm/TRAIN_A13_REPORT.md)

BL-MAGRPO completed update 8 with 18/50 exact match, 0.435 F1, and 2.282 s/task. Its GPU run succeeded before the wrapper reported a shell syntax error. The current queue scripts pass syntax checks, and BL-C3 has taken the GPU. [Baseline report](/workspace/arr_swarm/BASELINES_REPORT.md)

Verified both report manifests. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.