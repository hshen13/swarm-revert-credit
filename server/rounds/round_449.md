Amendment 33 X4 saved four Qwen3.8 S updates. A cuBLAS error interrupted scoring for update 5, but its rollout was saved. I extended the eager vLLM retry to cover that error, and all 19 focused CPU tests passed.

Detached link 5 was launched to resume update 5. GPU recovery is pending. [Job log](/workspace/arr_swarm/logs/a33_x4_S_train_link5.log)

[STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.