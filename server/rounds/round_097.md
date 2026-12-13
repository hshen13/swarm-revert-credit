Gemma-4-12B Stage D finished. On 50 development tasks, arm O scored 5/50 ungated and 6/50 gated exact match. GT and SF each scored 0/50, and the frozen one-agent reference scored 26/50. Ungated O averaged 1.183 seconds per task, meeting the time target and missing the accuracy target.

The updated report distinguishes scheduled optimizer steps from steps with training actions. O had 32, GT had zero, and SF had two. All 21 focused CPU tests passed. [Stage D report](/workspace/arr_swarm/TRAIN_A13_REPORT.md)

Qwen pilot part 21 is running. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.