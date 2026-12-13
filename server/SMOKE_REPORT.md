# Stage 0 smoke report

These checks use toy workloads. The pilot and main result tables use separate runs.

| Check | Cell | Status | Evidence | Observation |
|---|---|---|---|---|
| S-A | qwen35_9b E0 N=1 | PASS | [summary.json](results/smoke/speed/qwen35_9b/summary.json) |  |
| S-A | qwen35_9b E0 N=8 | PASS | [summary.json](results/smoke/speed/qwen35_9b/summary.json) |  |
| S-A | qwen35_9b E1 N=1 | PASS | [summary.json](results/smoke/speed/qwen35_9b/summary.json) |  |
| S-A | qwen35_9b E1 N=8 | PASS | [summary.json](results/smoke/speed/qwen35_9b/summary.json) |  |
| S-A | qwen35_9b E2 N=1 | PASS | [summary.json](results/smoke/speed/qwen35_9b/summary.json) |  |
| S-A | qwen35_9b E2 N=8 | PASS | [summary.json](results/smoke/speed/qwen35_9b/summary.json) |  |
| S-A | qwen35_9b E3 N=1 | PASS | [summary.json](results/smoke/speed/qwen35_9b/summary.json) |  |
| S-A | qwen35_9b E3 N=8 | PASS | [summary.json](results/smoke/speed/qwen35_9b/summary.json) |  |
| S-A | qwen35_9b E4 N=1 | PASS | [summary.json](results/smoke/speed/qwen35_9b/summary.json) |  |
| S-A | qwen35_9b E4 N=8 | PASS | [summary.json](results/smoke/speed/qwen35_9b/summary.json) |  |
| S-B | qwen35_9b musique I0 | PASS | [musique_I0.json](results/smoke/inference/qwen35_9b/qualified/musique_I0.json) | parsable 100.0%, cut 0.0% |
| S-B | qwen35_9b musique I0-think | INFO | [musique_I0-think.json](results/smoke/inference/qwen35_9b/qualified/musique_I0-think.json) | parsable 37.5%, cut 75.0%. fixed completion budget (A12) |
| S-B | qwen35_9b musique I0-think-long | INFO | [musique_I0-think-long.json](results/smoke/inference/qwen35_9b/qualified/musique_I0-think-long.json) | parsable 87.5%, cut 12.5%. fixed completion budget (A12) |
| S-B | qwen35_9b musique I1 | PASS | [musique_I1.json](results/smoke/inference/qwen35_9b/qualified/musique_I1.json) | parsable 100.0%, cut 0.0% |
| S-B | qwen35_9b musique I1-tok | PASS | [musique_I1-tok.json](results/smoke/inference/qwen35_9b/qualified/musique_I1-tok.json) | parsable 100.0%, cut 0.0% |
| S-B | qwen35_9b musique I2 | PASS | [musique_I2.json](results/smoke/inference/qwen35_9b/qualified/musique_I2.json) | parsable 100.0%, cut 3.1% |
| S-B | qwen35_9b musique I3 | PASS | [musique_I3.json](results/smoke/inference/qwen35_9b/qualified/musique_I3.json) | parsable 100.0%, cut 2.9% |
| S-B | qwen35_9b musique I4 | PASS | [musique_I4.json](results/smoke/inference/qwen35_9b/qualified/musique_I4.json) | parsable 100.0%, cut 0.0% |
| S-B | qwen35_9b musique I5 | PASS | [musique_I5.json](results/smoke/inference/qwen35_9b/qualified/musique_I5.json) | parsable 100.0%, cut 1.0% |
| S-B | qwen35_9b musique I5-nc | PASS | [musique_I5-nc.json](results/smoke/inference/qwen35_9b/qualified/musique_I5-nc.json) | parsable 100.0%, cut 1.9% |
| S-B | qwen35_9b musique I0-share | PASS | [musique_I0-share.json](results/smoke/inference/qwen35_9b/qualified/musique_I0-share.json) | parsable 100.0%, cut 3.1% |
| S-B | qwen35_9b musique seed | PASS | [musique_seed.json](results/smoke/inference/qwen35_9b/qualified/musique_seed.json) | parsable 100.0%, cut 0.0% |
| S-B | qwen35_9b hiddenbench I0 | FAIL | [hiddenbench_I0.json](results/smoke/inference/qwen35_9b/qualified/hiddenbench_I0.json) | parsable 87.5%, cut 12.5%. parsability below 90%, readout cuts 12.5% |
| S-B | qwen35_9b hiddenbench I0-think | INFO | [hiddenbench_I0-think.json](results/smoke/inference/qwen35_9b/qualified/hiddenbench_I0-think.json) | parsable 75.0%, cut 25.0%. fixed completion budget (A12) |
| S-B | qwen35_9b hiddenbench I0-think-long | INFO | [hiddenbench_I0-think-long.json](results/smoke/inference/qwen35_9b/qualified/hiddenbench_I0-think-long.json) | parsable 100.0%, cut 0.0%. fixed completion budget (A12) |
| S-B | qwen35_9b hiddenbench I1 | FAIL | [hiddenbench_I1.json](results/smoke/inference/qwen35_9b/qualified/hiddenbench_I1.json) | parsable 87.5%, cut 17.3%. parsability below 90%, readout cuts 17.3% |
| S-B | qwen35_9b hiddenbench I1-tok | FAIL | [hiddenbench_I1-tok.json](results/smoke/inference/qwen35_9b/qualified/hiddenbench_I1-tok.json) | parsable 87.5%, cut 15.9%. parsability below 90%, readout cuts 15.9% |
| S-B | qwen35_9b hiddenbench I2 | FAIL | [hiddenbench_I2.json](results/smoke/inference/qwen35_9b/qualified/hiddenbench_I2.json) | parsable 100.0%, cut 10.4%. baseline turn cuts 10.4% |
| S-B | qwen35_9b hiddenbench I3 | PASS | [hiddenbench_I3.json](results/smoke/inference/qwen35_9b/qualified/hiddenbench_I3.json) | parsable 100.0%, cut 2.7% |
| S-B | qwen35_9b hiddenbench I4 | FAIL | [hiddenbench_I4.json](results/smoke/inference/qwen35_9b/qualified/hiddenbench_I4.json) | parsable 100.0%, cut 4.2%. baseline turn cuts 6.2% |
| S-B | qwen35_9b hiddenbench I5 | PASS | [hiddenbench_I5.json](results/smoke/inference/qwen35_9b/qualified/hiddenbench_I5.json) | parsable 100.0%, cut 0.0% |
| S-B | qwen35_9b hiddenbench I5-nc | FAIL | [hiddenbench_I5-nc.json](results/smoke/inference/qwen35_9b/qualified/hiddenbench_I5-nc.json) | parsable 87.5%, cut 1.0%. parsability below 90%, readout cuts 12.5% |
| S-B | qwen35_9b apps I0 | FAIL | [apps_I0.json](results/smoke/inference/qwen35_9b/qualified/apps_I0.json) | parsable 87.5%, cut 12.5%. parsability below 90%, readout cuts 12.5% |
| S-B | qwen35_9b apps I0-think | INFO | [apps_I0-think.json](results/smoke/inference/qwen35_9b/qualified/apps_I0-think.json) | parsable 100.0%, cut 12.5%. fixed completion budget (A12) |
| S-B | qwen35_9b apps I0-think-long | INFO | [apps_I0-think-long.json](results/smoke/inference/qwen35_9b/qualified/apps_I0-think-long.json) | parsable 100.0%, cut 12.5%. fixed completion budget (A12) |
| S-B | qwen35_9b apps I1 | PASS | [apps_I1.json](results/smoke/inference/qwen35_9b/qualified/apps_I1.json) | parsable 100.0%, cut 1.9% |
| S-B | qwen35_9b apps I1-tok | PASS | [apps_I1-tok.json](results/smoke/inference/qwen35_9b/qualified/apps_I1-tok.json) | parsable 100.0%, cut 2.1% |
| S-B | qwen35_9b apps I2 | FAIL | [apps_I2.json](results/smoke/inference/qwen35_9b/qualified/apps_I2.json) | parsable 100.0%, cut 20.8%. baseline turn cuts 20.8% |
| S-B | qwen35_9b apps I3 | FAIL | [apps_I3.json](results/smoke/inference/qwen35_9b/qualified/apps_I3.json) | parsable 87.5%, cut 18.3%. parsability below 90%, baseline turn cuts 19.6% |
| S-B | qwen35_9b apps I4 | FAIL | [apps_I4.json](results/smoke/inference/qwen35_9b/qualified/apps_I4.json) | parsable 100.0%, cut 8.3%. baseline turn cuts 12.5% |
| S-B | qwen35_9b apps I5 | FAIL | [apps_I5.json](results/smoke/inference/qwen35_9b/qualified/apps_I5.json) | parsable 87.5%, cut 81.7%. parsability below 90%, readout cuts 12.5%, board post cuts 87.5% |
| S-B | qwen35_9b apps I5-nc | FAIL | [apps_I5-nc.json](results/smoke/inference/qwen35_9b/qualified/apps_I5-nc.json) | parsable 100.0%, cut 78.8%. board post cuts 85.4% |
| S-B | qwen35_9b livecodebench I0 | FAIL | [livecodebench_I0.json](results/smoke/inference/qwen35_9b/qualified/livecodebench_I0.json) | parsable 87.5%, cut 12.5%. parsability below 90%, readout cuts 12.5% |
| S-B | qwen35_9b livecodebench I0-think | INFO | [livecodebench_I0-think.json](results/smoke/inference/qwen35_9b/qualified/livecodebench_I0-think.json) | parsable 62.5%, cut 62.5%. fixed completion budget (A12) |
| S-B | qwen35_9b livecodebench I0-think-long | INFO | [livecodebench_I0-think-long.json](results/smoke/inference/qwen35_9b/qualified/livecodebench_I0-think-long.json) | parsable 75.0%, cut 62.5%. fixed completion budget (A12) |
| S-B | qwen35_9b livecodebench I1 | FAIL | [livecodebench_I1.json](results/smoke/inference/qwen35_9b/qualified/livecodebench_I1.json) | parsable 100.0%, cut 9.6%. readout cuts 9.6% |
| S-B | qwen35_9b livecodebench I1-tok | PASS | [livecodebench_I1-tok.json](results/smoke/inference/qwen35_9b/qualified/livecodebench_I1-tok.json) | parsable 100.0%, cut 4.2% |
| S-B | qwen35_9b livecodebench I2 | FAIL | [livecodebench_I2.json](results/smoke/inference/qwen35_9b/qualified/livecodebench_I2.json) | parsable 75.0%, cut 40.6%. parsability below 90%, baseline turn cuts 40.6% |
| S-B | qwen35_9b livecodebench I3 | FAIL | [livecodebench_I3.json](results/smoke/inference/qwen35_9b/qualified/livecodebench_I3.json) | parsable 100.0%, cut 31.7%. baseline turn cuts 33.9% |
| S-B | qwen35_9b livecodebench I4 | FAIL | [livecodebench_I4.json](results/smoke/inference/qwen35_9b/qualified/livecodebench_I4.json) | parsable 100.0%, cut 25.0%. baseline turn cuts 37.5% |
| S-B | qwen35_9b livecodebench I5 | FAIL | [livecodebench_I5.json](results/smoke/inference/qwen35_9b/qualified/livecodebench_I5.json) | parsable 100.0%, cut 87.5%. board post cuts 94.8% |
| S-B | qwen35_9b livecodebench I5-nc | FAIL | [livecodebench_I5-nc.json](results/smoke/inference/qwen35_9b/qualified/livecodebench_I5-nc.json) | parsable 100.0%, cut 91.3%. board post cuts 99.0% |
| S-B | qwen35_9b arxivmath_training I0 | FAIL | [arxivmath_training_I0.json](results/smoke/inference/qwen35_9b/qualified/arxivmath_training_I0.json) | parsable 100.0%, cut 37.5%, EM 50.0%, timeout 0, crash 0, kill 0. readout cuts 37.5% |
| S-B | qwen35_9b arxivmath_training I0-think | INFO | [arxivmath_training_I0-think.json](results/smoke/inference/qwen35_9b/qualified/arxivmath_training_I0-think.json) | parsable 0.0%, cut 100.0%, EM 0.0%, timeout 0, crash 0, kill 0. fixed completion budget (A12) |
| S-B | qwen35_9b arxivmath_training I0-think-long | INFO | [arxivmath_training_I0-think-long.json](results/smoke/inference/qwen35_9b/qualified/arxivmath_training_I0-think-long.json) | parsable 0.0%, cut 100.0%, EM 0.0%, timeout 0, crash 0, kill 0. fixed completion budget (A12) |
| S-B | qwen35_9b arxivmath_training I1 | FAIL | [arxivmath_training_I1.json](results/smoke/inference/qwen35_9b/qualified/arxivmath_training_I1.json) | parsable 100.0%, cut 50.0%, EM 25.0%, timeout 0, crash 0, kill 0. readout cuts 50.0% |
| S-B | qwen35_9b arxivmath_training I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen35_9b arxivmath_training I2 | FAIL | [arxivmath_training_I2_post128_final8192.json](results/smoke/inference/qwen35_9b/qualified/cap_trials/arxivmath_training_I2_post128_final8192.json) | parsable 81.2%, cut 57.3%, EM 0.0%, timeout 4, crash 0, kill 0. parsability below 90%, baseline turn cuts 57.3% |
| S-B | qwen35_9b arxivmath_training I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen35_9b arxivmath_training I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen35_9b arxivmath_training I5 | FAIL | [arxivmath_training_I5.json](results/smoke/inference/qwen35_9b/qualified/arxivmath_training_I5.json) | parsable 100.0%, cut 60.6%, EM 37.5%, timeout 0, crash 0, kill 0. board post cuts 65.6% |
| S-B | qwen35_9b arxivmath_training I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen35_9b arxivmath_training seed | FAIL | [arxivmath_training_seed.json](results/smoke/inference/qwen35_9b/qualified/arxivmath_training_seed.json) | parsable 72.0%, cut 44.0%, EM 12.0%, timeout 0, crash 0, kill 0. parsability below 90%, readout cuts 44.0% |
| S-B | qwen35_9b AIME26 I0 | FAIL | [AIME26_I0.json](results/smoke/inference/qwen35_9b/qualified/AIME26_I0.json) | parsable 87.5%, cut 37.5%, EM 75.0%, timeout 0, crash 0, kill 0. parsability below 90%, readout cuts 37.5% |
| S-B | qwen35_9b AIME26 I1-tok | FAIL | [AIME26_I1-tok.json](results/smoke/inference/qwen35_9b/qualified/AIME26_I1-tok.json) | parsable 100.0%, cut 50.0%, EM 75.0%, timeout 0, crash 0, kill 0. readout cuts 50.0% |
| S-B | qwen35_9b AIME26 I5 | FAIL | [AIME26_I5.json](results/smoke/inference/qwen35_9b/qualified/AIME26_I5.json) | parsable 100.0%, cut 51.0%, EM 87.5%, timeout 0, crash 0, kill 0. board post cuts 55.2% |
| S-B | qwen35_9b HMMT26 I0 | FAIL | [HMMT26_I0.json](results/smoke/inference/qwen35_9b/qualified/HMMT26_I0.json) | parsable 75.0%, cut 37.5%, EM 75.0%, timeout 0, crash 0, kill 0. parsability below 90%, readout cuts 37.5% |
| S-B | qwen35_9b HMMT26 I1-tok | FAIL | [HMMT26_I1-tok.json](results/smoke/inference/qwen35_9b/qualified/HMMT26_I1-tok.json) | parsable 100.0%, cut 37.5%, EM 75.0%, timeout 0, crash 0, kill 0. readout cuts 37.5% |
| S-B | qwen35_9b HMMT26 I5 | FAIL | [HMMT26_I5.json](results/smoke/inference/qwen35_9b/qualified/HMMT26_I5.json) | parsable 100.0%, cut 60.6%, EM 75.0%, timeout 0, crash 0, kill 0. board post cuts 65.6% |
| S-C | qwen35_9b judge parse probe | PASS | [judge_parse_probe.json](results/smoke/credit/qwen35_9b/judge_parse_probe.json) |  |
| S-C | qwen35_9b substitution, removal and A/A | PASS | [counterfactual.json](results/smoke/credit/qwen35_9b/counterfactual.json), [fork_noise.json](results/smoke/credit/qwen35_9b/fork_noise.json) |  |
| S-D | qwen35_9b R1 | FAIL | [step.json](adapters/smoke/qwen35_9b/musique/R1/update_1/step.json), [rollouts.json](results/smoke/training/qwen35_9b/musique/R1/update_1/rollouts.json), [rollouts.json](results/smoke/training/qwen35_9b/musique/R1/update_2/rollouts.json), [smoke_train_qwen35_9b_R1.exit](queue/smoke_train_qwen35_9b_R1.exit), [smoke_train_qwen35_9b_R1.log](logs/smoke_train_qwen35_9b_R1.log), [qwen35_9b.json](results/preflight/qwen35_9b.json) | timed out (exit 124), 16 rollout episodes, 1/2 updates saved |
| S-D | qwen35_9b R2 / Avalon-M1 | PASS | [adapter_eval.json](results/smoke/training/qwen35_9b/musique/R2/adapter_eval.json), [step.json](adapters/smoke/qwen35_9b/musique/R2/update_1/step.json), [step.json](adapters/smoke/qwen35_9b/musique/R2/update_2/step.json), [rollouts.json](results/smoke/training/qwen35_9b/musique/R2/update_1/rollouts.json), [rollouts.json](results/smoke/training/qwen35_9b/musique/R2/update_2/rollouts.json), [smoke_train_qwen35_9b_R2.exit](queue/smoke_train_qwen35_9b_R2.exit), [smoke_train_qwen35_9b_R2.log](logs/smoke_train_qwen35_9b_R2.log), [qwen35_9b.json](results/preflight/qwen35_9b.json) |  |
| S-D | qwen35_9b R3 | FAIL | [step.json](adapters/smoke/qwen35_9b/musique/R3/update_1/step.json), [rollouts.json](results/smoke/training/qwen35_9b/musique/R3/update_1/rollouts.json), [smoke_train_qwen35_9b_R3.exit](queue/smoke_train_qwen35_9b_R3.exit), [smoke_train_qwen35_9b_R3.log](logs/smoke_train_qwen35_9b_R3.log), [qwen35_9b.json](results/preflight/qwen35_9b.json) | timed out (exit 124), 8 rollout episodes, 1/2 updates saved |
| S-D | qwen35_9b R4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | qwen35_9b R5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | qwen35_9b R6 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | qwen35_9b R7 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | qwen35_9b R8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_12b E0 N=1 | PASS | [summary.json](results/smoke/speed/gemma4_12b/summary.json) |  |
| S-A | gemma4_12b E0 N=8 | PASS | [summary.json](results/smoke/speed/gemma4_12b/summary.json) |  |
| S-A | gemma4_12b E1 N=1 | PASS | [summary.json](results/smoke/speed/gemma4_12b/summary.json) |  |
| S-A | gemma4_12b E1 N=8 | PASS | [summary.json](results/smoke/speed/gemma4_12b/summary.json) |  |
| S-A | gemma4_12b E2 N=1 | PASS | [summary.json](results/smoke/speed/gemma4_12b/summary.json) |  |
| S-A | gemma4_12b E2 N=8 | PASS | [summary.json](results/smoke/speed/gemma4_12b/summary.json) |  |
| S-A | gemma4_12b E3 N=1 | PASS | [summary.json](results/smoke/speed/gemma4_12b/summary.json) |  |
| S-A | gemma4_12b E3 N=8 | PASS | [summary.json](results/smoke/speed/gemma4_12b/summary.json) |  |
| S-A | gemma4_12b E4 N=1 | PASS | [summary.json](results/smoke/speed/gemma4_12b/summary.json) |  |
| S-A | gemma4_12b E4 N=8 | PASS | [summary.json](results/smoke/speed/gemma4_12b/summary.json) |  |
| S-B | gemma4_12b musique I0 | PASS | [musique_I0.json](results/smoke/inference/gemma4_12b/qualified/musique_I0.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b musique I0-think | INFO | [musique_I0-think.json](results/smoke/inference/gemma4_12b/qualified/musique_I0-think.json) | parsable 50.0%, cut 50.0%. fixed completion budget (A12) |
| S-B | gemma4_12b musique I0-think-long | INFO | [musique_I0-think-long.json](results/smoke/inference/gemma4_12b/qualified/musique_I0-think-long.json) | parsable 87.5%, cut 12.5%. fixed completion budget (A12) |
| S-B | gemma4_12b musique I1 | PASS | [musique_I1.json](results/smoke/inference/gemma4_12b/qualified/musique_I1.json) | parsable 100.0%, cut 1.0% |
| S-B | gemma4_12b musique I1-tok | PASS | [musique_I1-tok.json](results/smoke/inference/gemma4_12b/qualified/musique_I1-tok.json) | parsable 100.0%, cut 2.5% |
| S-B | gemma4_12b musique I2 | PASS | [musique_I2.json](results/smoke/inference/gemma4_12b/qualified/musique_I2.json) | parsable 100.0%, cut 1.0% |
| S-B | gemma4_12b musique I3 | PASS | [musique_I3.json](results/smoke/inference/gemma4_12b/qualified/musique_I3.json) | parsable 100.0%, cut 1.1% |
| S-B | gemma4_12b musique I4 | PASS | [musique_I4.json](results/smoke/inference/gemma4_12b/qualified/musique_I4.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b musique I5 | PASS | [musique_I5.json](results/smoke/inference/gemma4_12b/qualified/musique_I5.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b musique I5-nc | PASS | [musique_I5-nc.json](results/smoke/inference/gemma4_12b/qualified/musique_I5-nc.json) | parsable 100.0%, cut 1.9% |
| S-B | gemma4_12b musique I0-share | PASS | [musique_I0-share.json](results/smoke/inference/gemma4_12b/qualified/musique_I0-share.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b musique seed | PASS | [musique_seed.json](results/smoke/inference/gemma4_12b/qualified/musique_seed.json) | parsable 98.0%, cut 2.0% |
| S-B | gemma4_12b hiddenbench I0 | PASS | [hiddenbench_I0.json](results/smoke/inference/gemma4_12b/qualified/hiddenbench_I0.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b hiddenbench I0-think | INFO | [hiddenbench_I0-think.json](results/smoke/inference/gemma4_12b/qualified/hiddenbench_I0-think.json) | parsable 62.5%, cut 37.5%. fixed completion budget (A12) |
| S-B | gemma4_12b hiddenbench I0-think-long | INFO | [hiddenbench_I0-think-long.json](results/smoke/inference/gemma4_12b/qualified/hiddenbench_I0-think-long.json) | parsable 87.5%, cut 12.5%. fixed completion budget (A12) |
| S-B | gemma4_12b hiddenbench I1 | PASS | [hiddenbench_I1.json](results/smoke/inference/gemma4_12b/qualified/hiddenbench_I1.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b hiddenbench I1-tok | PASS | [hiddenbench_I1-tok.json](results/smoke/inference/gemma4_12b/qualified/hiddenbench_I1-tok.json) | parsable 100.0%, cut 2.5% |
| S-B | gemma4_12b hiddenbench I2 | PASS | [hiddenbench_I2.json](results/smoke/inference/gemma4_12b/qualified/hiddenbench_I2.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b hiddenbench I3 | FAIL | [hiddenbench_I3.json](results/smoke/inference/gemma4_12b/qualified/hiddenbench_I3.json) | parsable 100.0%, cut 6.6%. baseline turn cuts 7.4% |
| S-B | gemma4_12b hiddenbench I4 | PASS | [hiddenbench_I4.json](results/smoke/inference/gemma4_12b/qualified/hiddenbench_I4.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b hiddenbench I5 | PASS | [hiddenbench_I5.json](results/smoke/inference/gemma4_12b/qualified/hiddenbench_I5.json) | parsable 100.0%, cut 1.9% |
| S-B | gemma4_12b hiddenbench I5-nc | PASS | [hiddenbench_I5-nc.json](results/smoke/inference/gemma4_12b/qualified/hiddenbench_I5-nc.json) | parsable 100.0%, cut 1.9% |
| S-B | gemma4_12b apps I0 | PASS | [apps_I0.json](results/smoke/inference/gemma4_12b/qualified/apps_I0.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b apps I0-think | INFO | [apps_I0-think.json](results/smoke/inference/gemma4_12b/qualified/apps_I0-think.json) | parsable 75.0%, cut 37.5%. fixed completion budget (A12) |
| S-B | gemma4_12b apps I0-think-long | INFO | [apps_I0-think-long.json](results/smoke/inference/gemma4_12b/qualified/apps_I0-think-long.json) | parsable 75.0%, cut 25.0%. fixed completion budget (A12) |
| S-B | gemma4_12b apps I1 | PASS | [apps_I1.json](results/smoke/inference/gemma4_12b/qualified/apps_I1.json) | parsable 100.0%, cut 1.9% |
| S-B | gemma4_12b apps I1-tok | FAIL | [apps_I1-tok.json](results/smoke/inference/gemma4_12b/qualified/apps_I1-tok.json) | parsable 100.0%, cut 5.0%. readout cuts 5.0% |
| S-B | gemma4_12b apps I2 | FAIL | [apps_I2.json](results/smoke/inference/gemma4_12b/qualified/apps_I2.json) | parsable 100.0%, cut 11.5%. baseline turn cuts 11.5% |
| S-B | gemma4_12b apps I3 | FAIL | [apps_I3.json](results/smoke/inference/gemma4_12b/qualified/apps_I3.json) | parsable 100.0%, cut 5.1%. baseline turn cuts 5.7% |
| S-B | gemma4_12b apps I4 | PASS | [apps_I4.json](results/smoke/inference/gemma4_12b/qualified/apps_I4.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b apps I5 | FAIL | [apps_I5.json](results/smoke/inference/gemma4_12b/qualified/apps_I5.json) | parsable 100.0%, cut 46.2%. board post cuts 50.0% |
| S-B | gemma4_12b apps I5-nc | FAIL | [apps_I5-nc.json](results/smoke/inference/gemma4_12b/qualified/apps_I5-nc.json) | parsable 100.0%, cut 44.2%. board post cuts 47.9% |
| S-B | gemma4_12b livecodebench I0 | PASS | [livecodebench_I0.json](results/smoke/inference/gemma4_12b/qualified/livecodebench_I0.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b livecodebench I0-think | INFO | [livecodebench_I0-think.json](results/smoke/inference/gemma4_12b/qualified/livecodebench_I0-think.json) | parsable 50.0%, cut 75.0%. fixed completion budget (A12) |
| S-B | gemma4_12b livecodebench I0-think-long | INFO | [livecodebench_I0-think-long.json](results/smoke/inference/gemma4_12b/qualified/livecodebench_I0-think-long.json) | parsable 50.0%, cut 75.0%. fixed completion budget (A12) |
| S-B | gemma4_12b livecodebench I1 | PASS | [livecodebench_I1.json](results/smoke/inference/gemma4_12b/qualified/livecodebench_I1.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b livecodebench I1-tok | PASS | [livecodebench_I1-tok.json](results/smoke/inference/gemma4_12b/qualified/livecodebench_I1-tok.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b livecodebench I2 | FAIL | [livecodebench_I2.json](results/smoke/inference/gemma4_12b/qualified/livecodebench_I2.json) | parsable 87.5%, cut 20.8%. parsability below 90%, baseline turn cuts 20.8% |
| S-B | gemma4_12b livecodebench I3 | FAIL | [livecodebench_I3.json](results/smoke/inference/gemma4_12b/qualified/livecodebench_I3.json) | parsable 100.0%, cut 5.3%. baseline turn cuts 6.0% |
| S-B | gemma4_12b livecodebench I4 | PASS | [livecodebench_I4.json](results/smoke/inference/gemma4_12b/qualified/livecodebench_I4.json) | parsable 100.0%, cut 0.0% |
| S-B | gemma4_12b livecodebench I5 | FAIL | [livecodebench_I5.json](results/smoke/inference/gemma4_12b/qualified/livecodebench_I5.json) | parsable 100.0%, cut 71.2%. board post cuts 77.1% |
| S-B | gemma4_12b livecodebench I5-nc | FAIL | [livecodebench_I5-nc.json](results/smoke/inference/gemma4_12b/qualified/livecodebench_I5-nc.json) | parsable 100.0%, cut 71.2%. board post cuts 77.1% |
| S-B | gemma4_12b arxivmath_training I0 | PASS | [arxivmath_training_I0.json](results/smoke/inference/gemma4_12b/qualified/arxivmath_training_I0.json) | parsable 100.0%, cut 0.0%, EM 12.5%, timeout 0, crash 0, kill 0 |
| S-B | gemma4_12b arxivmath_training I0-think | INFO | [arxivmath_training_I0-think.json](results/smoke/inference/gemma4_12b/qualified/arxivmath_training_I0-think.json) | parsable 37.5%, cut 62.5%, EM 0.0%, timeout 0, crash 0, kill 0. fixed completion budget (A12) |
| S-B | gemma4_12b arxivmath_training I0-think-long | INFO | [arxivmath_training_I0-think-long.json](results/smoke/inference/gemma4_12b/qualified/arxivmath_training_I0-think-long.json) | parsable 25.0%, cut 75.0%, EM 0.0%, timeout 0, crash 0, kill 0. fixed completion budget (A12) |
| S-B | gemma4_12b arxivmath_training I1 | PASS | [arxivmath_training_I1.json](results/smoke/inference/gemma4_12b/qualified/arxivmath_training_I1.json) | parsable 100.0%, cut 1.9%, EM 12.5%, timeout 0, crash 0, kill 0 |
| S-B | gemma4_12b arxivmath_training I1-tok | PASS | [arxivmath_training_I1-tok.json](results/smoke/inference/gemma4_12b/qualified/arxivmath_training_I1-tok.json) | parsable 100.0%, cut 0.0%, EM 12.5%, timeout 0, crash 0, kill 0 |
| S-B | gemma4_12b arxivmath_training I2 | FAIL | [arxivmath_training_I2.json](results/smoke/inference/gemma4_12b/qualified/arxivmath_training_I2.json) | parsable 100.0%, cut 17.7%, EM 12.5%, timeout 0, crash 0, kill 0. baseline turn cuts 17.7% |
| S-B | gemma4_12b arxivmath_training I3 | PASS | [arxivmath_training_I3.json](results/smoke/inference/gemma4_12b/qualified/arxivmath_training_I3.json) | parsable 100.0%, cut 3.6%, EM 25.0%, timeout 0, crash 0, kill 0 |
| S-B | gemma4_12b arxivmath_training I4 | PASS | [arxivmath_training_I4.json](results/smoke/inference/gemma4_12b/qualified/arxivmath_training_I4.json) | parsable 100.0%, cut 0.0%, EM 12.5%, timeout 0, crash 0, kill 0 |
| S-B | gemma4_12b arxivmath_training I5 | PASS | [arxivmath_training_I5.json](results/smoke/inference/gemma4_12b/qualified/arxivmath_training_I5.json) | parsable 100.0%, cut 1.9%, EM 50.0%, timeout 0, crash 0, kill 0 |
| S-B | gemma4_12b arxivmath_training I5-nc | PASS | [arxivmath_training_I5-nc.json](results/smoke/inference/gemma4_12b/qualified/arxivmath_training_I5-nc.json) | parsable 100.0%, cut 3.8%, EM 37.5%, timeout 0, crash 0, kill 0 |
| S-B | gemma4_12b arxivmath_training seed | PASS | [arxivmath_training_seed.json](results/smoke/inference/gemma4_12b/qualified/arxivmath_training_seed.json) | parsable 96.0%, cut 4.0%, EM 14.0%, timeout 0, crash 0, kill 0 |
| S-B | gemma4_12b AIME26 I0 | FAIL | [AIME26_I0.json](results/smoke/inference/gemma4_12b/qualified/AIME26_I0.json) | parsable 87.5%, cut 12.5%, EM 75.0%, timeout 0, crash 0, kill 0. parsability below 90%, readout cuts 12.5% |
| S-B | gemma4_12b AIME26 I1-tok | FAIL | [AIME26_I1-tok.json](results/smoke/inference/gemma4_12b/qualified/AIME26_I1-tok.json) | parsable 87.5%, cut 20.0%, EM 62.5%, timeout 0, crash 0, kill 0. parsability below 90%, readout cuts 20.0% |
| S-B | gemma4_12b AIME26 I5 | FAIL | [AIME26_I5.json](results/smoke/inference/gemma4_12b/qualified/AIME26_I5.json) | parsable 100.0%, cut 18.3%, EM 75.0%, timeout 0, crash 0, kill 0. board post cuts 19.8% |
| S-B | gemma4_12b HMMT26 I0 | FAIL | [HMMT26_I0.json](results/smoke/inference/gemma4_12b/qualified/HMMT26_I0.json) | parsable 50.0%, cut 50.0%, EM 50.0%, timeout 0, crash 0, kill 0. parsability below 90%, readout cuts 50.0% |
| S-B | gemma4_12b HMMT26 I1-tok | FAIL | [HMMT26_I1-tok.json](results/smoke/inference/gemma4_12b/qualified/HMMT26_I1-tok.json) | parsable 75.0%, cut 29.2%, EM 75.0%, timeout 0, crash 0, kill 0. parsability below 90%, readout cuts 29.2% |
| S-B | gemma4_12b HMMT26 I5 | FAIL | [HMMT26_I5.json](results/smoke/inference/gemma4_12b/qualified/HMMT26_I5.json) | parsable 100.0%, cut 24.0%, EM 75.0%, timeout 0, crash 0, kill 0. board post cuts 26.0% |
| S-C | gemma4_12b judge parse probe | PASS | [judge_parse_probe.json](results/smoke/credit/gemma4_12b/judge_parse_probe.json), [credit.py](code/swarm/credit.py) | Saved response replayed with the JSON score format fix |
| S-C | gemma4_12b substitution, removal and A/A | PASS | [counterfactual.json](results/smoke/credit/gemma4_12b/counterfactual.json), [fork_noise.json](results/smoke/credit/gemma4_12b/fork_noise.json) |  |
| S-D | gemma4_12b R1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_12b R2 / Avalon-M1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_12b R3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_12b R4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_12b R5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_12b R6 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_12b R7 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_12b R8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_26b E0 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_26b E0 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_26b E1 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_26b E1 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_26b E2 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_26b E2 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_26b E3 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_26b E3 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_26b E4 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_26b E4 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b musique I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b musique I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b musique I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b musique I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b musique I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b musique I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b musique I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b musique I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b musique I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b musique I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b musique I0-share | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b hiddenbench I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b hiddenbench I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b hiddenbench I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b hiddenbench I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b hiddenbench I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b hiddenbench I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b hiddenbench I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b hiddenbench I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b hiddenbench I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b hiddenbench I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b apps I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b apps I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b apps I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b apps I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b apps I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b apps I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b apps I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b apps I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b apps I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b apps I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b livecodebench I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b livecodebench I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b livecodebench I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b livecodebench I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b livecodebench I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b livecodebench I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b livecodebench I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b livecodebench I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b livecodebench I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b livecodebench I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b arxivmath_training I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b arxivmath_training I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b arxivmath_training I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b arxivmath_training I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b arxivmath_training I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b arxivmath_training I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b arxivmath_training I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b arxivmath_training I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b arxivmath_training I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b arxivmath_training I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b AIME26 I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b AIME26 I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b AIME26 I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b HMMT26 I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b HMMT26 I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_26b HMMT26 I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_26b R1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_26b R2 / Avalon-M1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_26b R3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_26b R4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_26b R5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_26b R6 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_26b R7 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_26b R8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | qwen38 E0 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | qwen38 E0 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | qwen38 E1 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | qwen38 E1 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | qwen38 E2 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | qwen38 E2 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | qwen38 E3 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | qwen38 E3 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | qwen38 E4 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | qwen38 E4 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 musique I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 musique I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 musique I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 musique I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 musique I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 musique I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 musique I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 musique I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 musique I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 musique I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 musique I0-share | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 hiddenbench I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 hiddenbench I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 hiddenbench I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 hiddenbench I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 hiddenbench I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 hiddenbench I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 hiddenbench I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 hiddenbench I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 hiddenbench I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 hiddenbench I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 apps I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 apps I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 apps I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 apps I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 apps I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 apps I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 apps I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 apps I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 apps I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 apps I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 livecodebench I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 livecodebench I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 livecodebench I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 livecodebench I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 livecodebench I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 livecodebench I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 livecodebench I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 livecodebench I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 livecodebench I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 livecodebench I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 arxivmath_training I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 arxivmath_training I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 arxivmath_training I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 arxivmath_training I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 arxivmath_training I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 arxivmath_training I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 arxivmath_training I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 arxivmath_training I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 arxivmath_training I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 arxivmath_training I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 AIME26 I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 AIME26 I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 AIME26 I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 HMMT26 I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 HMMT26 I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | qwen38 HMMT26 I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | qwen38 R1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | qwen38 R2 / Avalon-M1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | qwen38 R3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | qwen38 R4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | qwen38 R5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | qwen38 R6 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | qwen38 R7 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | qwen38 R8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_31b E0 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_31b E0 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_31b E1 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_31b E1 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_31b E2 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_31b E2 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_31b E3 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_31b E3 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_31b E4 N=1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-A | gemma4_31b E4 N=8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b musique I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b musique I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b musique I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b musique I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b musique I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b musique I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b musique I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b musique I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b musique I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b musique I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b musique I0-share | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b hiddenbench I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b hiddenbench I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b hiddenbench I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b hiddenbench I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b hiddenbench I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b hiddenbench I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b hiddenbench I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b hiddenbench I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b hiddenbench I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b hiddenbench I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b apps I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b apps I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b apps I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b apps I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b apps I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b apps I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b apps I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b apps I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b apps I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b apps I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b livecodebench I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b livecodebench I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b livecodebench I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b livecodebench I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b livecodebench I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b livecodebench I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b livecodebench I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b livecodebench I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b livecodebench I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b livecodebench I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b arxivmath_training I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b arxivmath_training I0-think | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b arxivmath_training I0-think-long | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b arxivmath_training I1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b arxivmath_training I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b arxivmath_training I2 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b arxivmath_training I3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b arxivmath_training I4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b arxivmath_training I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b arxivmath_training I5-nc | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b AIME26 I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b AIME26 I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b AIME26 I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b HMMT26 I0 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b HMMT26 I1-tok | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-B | gemma4_31b HMMT26 I5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_31b R1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_31b R2 / Avalon-M1 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_31b R3 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_31b R4 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_31b R5 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_31b R6 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_31b R7 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-D | gemma4_31b R8 | BUDGET-LIMITED |  | Stage 0 cap reached. A21 schedules selected checks separately before first use. |
| S-C | Amendment 03 credit rubric and judge settings | HELD |  | A11 |
| S-D | OURS and amendment 03 ablations | HELD |  | A11 |
| S-E | Inference seeds and distinct output counts | PASS |  | Per-request seeds and per-problem distinct counts are in the S-B files |
| S-F | crash | PASS | [qwen35_9b.json](results/smoke/process/qwen35_9b.json) |  |
| S-F | timeout | PASS | [qwen35_9b.json](results/smoke/process/qwen35_9b.json) |  |
| S-F | Lock reacquisition by the next smoke job | PASS | [smoke_process_qwen35_9b.log](logs/smoke_process_qwen35_9b.log), [smoke_train_qwen35_9b_R1.log](logs/smoke_train_qwen35_9b_R1.log) |  |
| S-F | Coding scorer runner break tests | PASS | [cpu_probes.json](results/runner/sandbox_probe/cpu_probes.json), [broker_probes.json](results/runner/sandbox_probe/broker_probes.json), [cpu_tests_round013.log](logs/cpu_tests_round013.log) |  |
| S-F | MathArena confined-input and unequal-pair checks | PASS | [cpu_tests_round013.log](logs/cpu_tests_round013.log) |  |
| S-F | MathArena gold-answer check | INFO | [gold_check.json](results/runner/t2/gold_check.json) | 30 of 3638 gold answers failed |

## A18 MathArena gold exclusions

The checker pin was kept at `d98156fa67822629b7554faabeeea5682f4ad0ca`. The frozen [exclusion list](plan/matharena_gold_exclusions.json) has SHA-256 `d023b0f2bbd65f76caf3dae1b3502b16c07d45fd842fb24bada10bd9a487bb84`.

| Dataset / split | Original | Gold exclusions | Used | Status |
|---|---:|---:|---:|---|
| arxivmath_0126/test | 23 | 0 | 23 | Scorable |
| arxivmath_0226/test | 32 | 0 | 32 | Scorable |
| arxivmath_0326/test | 30 | 0 | 30 | Scorable |
| arxivmath_0426/test | 40 | 0 | 40 | Scorable |
| arxivmath_0526/test | 40 | 0 | 40 | Scorable |
| arxivmath_0626/test | 48 | 0 | 48 | Scorable |
| arxivmath_0826/test | 57 | 1 | 56 | Scorable |
| arxivmath_0926/test | 53 | 0 | 53 | Scorable |
| arxivmath_1026/test | 47 | 28 | 0 | Not scorable with the pinned checker |
| AIME26/test | 22 | 0 | 22 | Scorable |
| HMMT26/test | 25 | 0 | 25 | Scorable |
| smallmath/test | 600 | 0 | 600 | Scorable |
| AIME26/smoke | 8 | 0 | 8 | Scorable |
| HMMT26/smoke | 8 | 0 | 8 | Scorable |
| arxivmath_training/dev | 200 | 0 | 200 | Scorable |
| arxivmath_training/train | 2405 | 1 | 2404 | Scorable |

## S-G measured costs

Completed GPU holds total 9.993 of 10 GPU hours.

The launch allowance reserves time for timestamp rounding and timeout cleanup. No GPU time remains available for another smoke job.

Rates use saved training rollouts and completed updates. Arm time includes interrupted attempts.

| Base | Generation tokens/s | Training tokens/s | Peak training GB | Completed updates | GPU hours used | GPU hours by training arm |
|---|---:|---:|---:|---:|---:|---|
| qwen35_9b | 400.9 | 101.4 | 28.46 | 4 | 5.70 | R1 0.83, R2 0.11, R3 0.15 |
| gemma4_12b | Pending | Pending | Pending | 0 | 4.30 | Pending |
| gemma4_26b | Pending | Pending | Pending | 0 | 0.00 | Pending |
| qwen38 | Pending | Pending | Pending | 0 | 0.00 | Pending |
| gemma4_31b | Pending | Pending | Pending | 0 | 0.00 | Pending |

A13 sets the baseline training allocation from the P-5 cost pilot.

## Smoke part 2

A21 completed holds used 0.000 of 6 GPU hours.

| Check | Status | Timeout s | Evidence | Observation |
|---|---|---:|---|---|
| S-D qwen35_9b R1 | PENDING | 5742 | [R1_timeout.json](plan/smoke_part2/R1_timeout.json) |  |
| S-D qwen35_9b R3 | PENDING | 1069 | [R3_timeout.json](plan/smoke_part2/R3_timeout.json) |  |
| S-D qwen35_9b R4 | PENDING | 599 | [R4_timeout.json](plan/smoke_part2/R4_timeout.json) |  |
| S-D qwen35_9b R5 | PENDING |  |  |  |
| S-D qwen35_9b R6 | PENDING |  |  |  |
| S-D qwen35_9b R7 | PENDING |  |  |  |
| S-D qwen35_9b R8 | PENDING |  |  |  |
| S-A gemma4_26b E1 N=1 | PENDING |  |  |  |
| S-A gemma4_26b E1 N=8 | PENDING |  |  |  |
| S-A gemma4_26b E4 N=1 | PENDING |  |  |  |
| S-A gemma4_26b E4 N=8 | PENDING |  |  |  |
| S-B gemma4_26b musique I0 | PENDING |  |  |  |
| S-B gemma4_26b musique I5 | PENDING |  |  |  |
| S-B gemma4_26b AIME26 I0 | PENDING |  |  |  |
| S-B gemma4_26b AIME26 I5 | PENDING |  |  |  |
| S-A qwen38 E1 N=1 | PENDING |  |  |  |
| S-A qwen38 E1 N=8 | PENDING |  |  |  |
| S-A qwen38 E4 N=1 | PENDING |  |  |  |
| S-A qwen38 E4 N=8 | PENDING |  |  |  |
| S-B qwen38 musique I0 | PENDING |  |  |  |
| S-B qwen38 musique I5 | PENDING |  |  |  |
| S-B qwen38 AIME26 I0 | PENDING |  |  |  |
| S-B qwen38 AIME26 I5 | PENDING |  |  |  |
| S-A gemma4_31b E1 N=1 | PENDING |  |  |  |
| S-A gemma4_31b E1 N=8 | PENDING |  |  |  |
| S-A gemma4_31b E4 N=1 | PENDING |  |  |  |
| S-A gemma4_31b E4 N=8 | PENDING |  |  |  |
| S-B gemma4_31b musique I0 | PENDING |  |  |  |
| S-B gemma4_31b musique I5 | PENDING |  |  |  |
| S-B gemma4_31b AIME26 I0 | PENDING |  |  |  |
| S-B gemma4_31b AIME26 I5 | PENDING |  |  |  |