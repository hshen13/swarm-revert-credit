The 18 A32 reference reruns are running under the GPU lock. The detached chain will reuse calibration and then start H1 on the repaired split. R4 remains pending.

The pre-repair H1 hold used 1.86 GPU-hours, charged to the H1 cap. Its launcher hit a shell parse error after releasing the lock. The current dispatcher passed `bash -n`. [STATE.md](/workspace/arr_swarm/STATE.md)