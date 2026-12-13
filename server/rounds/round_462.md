Amendment 34 Part 1 is recorded. On H300, cone credit improved exact match by 0.1 percentage points over card-only credit (95% CI −2.0 to +2.1) and 6.1 points over group credit (95% CI +2.1 to +10.1). Four of six predictions were met. [Training report](/workspace/arr_swarm/TRAIN_A13_REPORT.md:1348)

The third one-wave seed saved six updates and all update-7 rollouts before an eager vLLM crash. I extended the bounded retry to cover failures during reference scoring. All 17 focused CPU tests passed, and the detached GPU job will resume from the saved rollouts. [Job log](/workspace/arr_swarm/logs/a34_W1-S-s3_train_link2.log)

[STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.