Qwen D0 completed on all 50 development items. The base scored **12/50** at 1.002 s per task, the trained adapter scored **19/50** at 1.548 s, and the serialized-answerer control scored **17/50** at 1.420 s. The control passed D-1 with a paired exact-match difference of 0 points (95% CI −6 to +6). [Stage D report](/workspace/arr_swarm/TRAIN_A13_REPORT.md)

Pilot part 20 timed out after saving the APPS I3 row at 5.0% exact match. All 67 CPU tests passed. [Pilot report](/workspace/arr_swarm/PILOT_REPORT.md)

The Stage D report now shows its own padding check as pending. The check is queued before D1, and [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.