# Amendment 10 — reader credit on MuSiQue

## Stage A — saved I7 rollouts

Pearson correlation with the indicator that a reader output posted a gold hop fact, centred within each task. Intervals are 95% percentile intervals from 1,000 task bootstrap draws. C3's logistic model fits rollout EM using counts of posted cards, reused cards and reader waves, with the target task left out. Post length is the untrained reference.

Each width has one saved rollout per task. C0 is identically zero under its group baseline, so its correlation is undefined. C2 equals C1 on these data. The outcome-only signal Y in the replication table is the pooled raw signal used in the registration. Qwen at B=4 had no correct outcomes, so its C3 credit and raw Y correlations are also undefined.

| Base | B | Tasks | Reader outputs | Rule | r | 95% interval | r² |
|---|---:|---:|---:|---|---:|---|---:|
| qwen35_9b | 4 | 50 | 400 | C0 | — | — | — |
| qwen35_9b | 4 | 50 | 400 | C1 | 0.641 | 0.548 to 0.738 | 0.411 |
| qwen35_9b | 4 | 50 | 400 | C2 | 0.641 | 0.548 to 0.738 | 0.411 |
| qwen35_9b | 4 | 50 | 400 | C3 | — | — | — |
| qwen35_9b | 4 | 50 | 400 | length | 0.162 | 0.109 to 0.229 | 0.026 |
| qwen35_9b | 16 | 50 | 1808 | C0 | — | — | — |
| qwen35_9b | 16 | 50 | 1808 | C1 | 0.490 | 0.427 to 0.566 | 0.240 |
| qwen35_9b | 16 | 50 | 1808 | C2 | 0.490 | 0.427 to 0.566 | 0.240 |
| qwen35_9b | 16 | 50 | 1808 | C3 | 0.013 | 0.009 to 0.019 | 0.000 |
| qwen35_9b | 16 | 50 | 1808 | length | 0.117 | 0.078 to 0.159 | 0.014 |
| gemma4_12b | 4 | 50 | 480 | C0 | — | — | — |
| gemma4_12b | 4 | 50 | 480 | C1 | 0.687 | 0.590 to 0.802 | 0.472 |
| gemma4_12b | 4 | 50 | 480 | C2 | 0.687 | 0.590 to 0.802 | 0.472 |
| gemma4_12b | 4 | 50 | 480 | C3 | -0.034 | -0.055 to -0.023 | 0.001 |
| gemma4_12b | 4 | 50 | 480 | length | 0.251 | 0.169 to 0.347 | 0.063 |
| gemma4_12b | 16 | 50 | 1920 | C0 | — | — | — |
| gemma4_12b | 16 | 50 | 1920 | C1 | 0.607 | 0.531 to 0.703 | 0.368 |
| gemma4_12b | 16 | 50 | 1920 | C2 | 0.607 | 0.531 to 0.703 | 0.368 |
| gemma4_12b | 16 | 50 | 1920 | C3 | 0.001 | -0.000 to 0.003 | 0.000 |
| gemma4_12b | 16 | 50 | 1920 | length | 0.238 | 0.179 to 0.328 | 0.057 |

## Replication of the registered signals

The fused upper reference is fitted on the hop annotation with the task left out. The training credit rules use only the model outputs, machine checks and scored team outcomes.

| Base | B | Source | Y r² | M r² | U r² | Fused r² |
|---|---:|---|---:|---:|---:|---:|
| qwen35_9b | 4 | recomputed | — | 0.423 | 0.174 | 0.396 |
| qwen35_9b | 16 | recomputed | 0.004 | 0.246 | 0.241 | 0.343 |
| qwen35_9b | 16 | registered | 0.004 | 0.246 | 0.241 | 0.343 |
| gemma4_12b | 4 | recomputed | 0.036 | 0.469 | 0.224 | 0.453 |
| gemma4_12b | 16 | recomputed | 0.021 | 0.387 | 0.327 | 0.480 |
| gemma4_12b | 16 | registered | 0.021 | 0.387 | 0.327 | 0.480 |

## Stage A2 — frozen answerer difference credit

The same final-answer prompt scores the gold answer on the full, empty, and card-removed boards. The registered reader prompt scores the visible text of later cards under each earlier-card removal. Scores use BF16 forwards and FP32 untempered token log-probabilities, with no terminating token. Partial cells are descriptive. The gate requires all registered tasks.

| Base | Tasks | D r [95% interval] | C r [95% interval] | C1 r | C4 gate | Posted cards | AUC D / C / Y / U | Non-gold D < 0 | Gap mean / MAE | Score GPU s |
|---|---:|---|---|---:|---|---:|---|---|---|---:|
| qwen35_9b | 50/50 | 0.377 [0.225 to 0.502] | 0.400 [0.238 to 0.537] | 0.490 | failed | 191 | 0.637 / 0.656 / 0.606 / 0.660 | 75/140 (0.536) | -1.614 / 3.478 | 33.545 |
| gemma4_12b | 50/50 | 0.387 [0.204 to 0.540] | 0.389 [0.205 to 0.541] | 0.607 | failed | 124 | 0.654 / 0.651 / 0.591 / 0.669 | 32/74 (0.432) | 3.211 / 5.424 | 20.330 |

## A35 — last-hop dependence at B=16

The saved rollouts reproduce the author's counts. On both bases every correct answer had the last-hop fact on the board. Most last-hop facts were posted in the first wave, before readers could use cards from an earlier wave.

| Base | EM with last hop | EM with all hops | EM with last hop and earlier hop missing | EM without last hop | Last hop first posted in wave 1 | Last-hop owner outputs with bridge visible | Mean D in nats, last / earlier / other |
|---|---:|---:|---:|---:|---:|---:|---|
| qwen35_9b | 11/18 | 4/7 | 7/11 | 0/32 | 15/18 | 14 | +10.4 / -0.5 / -0.2 |
| gemma4_12b | 12/20 | 3/5 | 9/15 | 0/30 | 20/20 | 0 | +14.8 / -0.9 / +0.2 |

## Stage B — learning curves

A35 held the remaining Stage B cells after Stage A2. Qwen C0 was already running at the ruling. Its one-update observation is descriptive. The Qwen C1 result is retained. C4's Stage A2 gate failed on both bases.

Update 0 reuses the matching Amendment 09 I7 and default one-agent runs. After a budget reduction, the last completed scheduled update is evaluated even when it precedes update 4. Paired changes use the matching update-0 row and the same problem resamples as the EM intervals.

| Base | Arm | Update | EM [95% interval] | Paired EM change [95% interval] | Median s/task | Written / board by hop (first, middle, last, all) | Nonowner NONE | Posted gold | Posted share | Checks by kind | Cut / unparsable | Cumulative GPU s |
|---|---|---:|---|---|---:|---|---:|---:|---:|---|---|---:|
| gemma4_12b | reference: one agent | 0 | 0.520 [0.380 to 0.660] | — | 5.789 | — | — | — | — | — | 0.040 / 0.040 | 473.341 |
| gemma4_12b | shared_I7 | 0 | 0.240 [0.120 to 0.360] | — | 3.504 | 0.380, 0.260 / 0.545, 0.485 / 0.600, 0.400 / 0.504, 0.368 | 0.808 | 0.403 | 0.065 | answer_outside_quote 20, duplicate 40, format 82, none 1463, posted 124, quote_outside_share 191 | 0.048 / 0.280 | 223.271 |
| qwen35_9b | C0 | 1 | 0.220 [0.100 to 0.340] | 0.000 [0.000 to 0.000] | 4.105 | 0.520, 0.420 / 0.636, 0.333 / 0.680, 0.360 / 0.609, 0.376 | 0.122 | 0.256 | 0.105 | answer_outside_quote 88, duplicate 115, format 424, none 224, posted 199, quote_outside_share 854 | 0.040 / 0.000 | 1633.664 |
| qwen35_9b | C1 | 1 | 0.220 [0.100 to 0.340] | 0.000 [0.000 to 0.000] | 4.425 | 0.520, 0.420 / 0.636, 0.333 / 0.660, 0.360 / 0.602, 0.376 | 0.123 | 0.260 | 0.104 | answer_outside_quote 86, duplicate 113, format 425, none 224, posted 196, quote_outside_share 844 | 0.040 / 0.000 | 1737.521 |
| qwen35_9b | reference: one agent | 0 | 0.460 [0.320 to 0.600] | — | 4.821 | — | — | — | — | — | 0.280 / 0.260 | 411.018 |
| qwen35_9b | shared_I7 | 0 | 0.220 [0.100 to 0.340] | — | 2.934 | 0.520, 0.420 / 0.636, 0.333 / 0.680, 0.360 / 0.609, 0.376 | 0.126 | 0.267 | 0.106 | answer_outside_quote 84, duplicate 103, format 432, none 217, posted 191, quote_outside_share 781 | 0.041 / 0.000 | 244.593 |

| Base | Arm | Update | Reader credit r [95% interval] | Mean / max log-probability delta | Update GPU s | C4 scoring GPU s |
|---|---|---:|---|---|---:|---:|
| qwen35_9b | C0 | 1 | 0.016 [-0.005 to 0.037] | 0.003 / 0.623 | 902.079 | — |
| qwen35_9b | C1 | 1 | 0.524 [0.451 to 0.604] | 0.003 / 0.523 | 967.168 | — |

qwen35_9b uses 1 updates per arm. The first C1 update held the GPU for 1354.2 seconds. The reserved evaluation time per checkpoint is 583.2 seconds.
The forecast exceeded the cell budget even for one update. The recorded hold enforces the cap.

## Qwen3.8-27B diagnostic

The one-agent rows use the frozen Qwen3.5-9B no-thinking and default caps from Amendment 09.

| Row | Items saved | EM [95% interval] | Median s/task | Nonowner NONE | Posted gold | Checks by kind |
|---|---:|---|---:|---:|---:|---|
| I7 | 50/50 | 0.240 [0.120 to 0.360] | 15.878 | 0.147 | 0.254 | answer_outside_quote 28, duplicate 113, format 1448, none 327, posted 244, quote_outside_share 400 |
| no_thinking | 50/50 | 0.440 [0.300 to 0.580] | 11.573 | — | — | — |
| default | 38/50 | 0.579 [0.421 to 0.737] | 20.780 | — | — | — |

The diagnostic reached its time limit. The default reference summarizes only its saved items.

On the same items, format failures were 56.6% for Qwen3.8-27B and 23.9% for Qwen3.5-9B. Readers without a gold paragraph wrote NONE on 14.7% and 12.6% of outputs, respectively.

## Registered predictions

Q4's series-model EM predictions are 0.30 for Qwen and 0.29 for Gemma.

**gemma4_12b**
- Q1. not tested, held by the author after stage A2.
- Q2. not tested, held by the author after stage A2.
- Q3. not tested, held by the author after stage A2.
- Q4. not tested, held by the author after stage A2.
- R1. failed.
- R2. failed.
- R3. not tested, C4 gate failed.

**qwen35_9b**
- Q1. not tested under A35 (one update) (board change 0.000).
- Q2. failed (posted share change -0.002, gold share change -0.007).
- Q3. not tested, held by the author after stage A2.
- Q4. not tested, held by the author after stage A2.
- R1. failed.
- R2. failed.
- R3. not tested, C4 gate failed.

## GPU holds

| Job | Lock seconds | Exit |
|---|---:|---:|
| credit_v3_gemma4_12b_A2 | 39 | 0 |
| credit_v3_qwen35_9b_A2 | 56 | 0 |
| credit_v3_qwen35_9b_C0 | 1673 | 0 |
| credit_v3_qwen35_9b_C1 | 1782 | 0 |
| credit_v3_qwen35_9b_C3 | 50 | 143 |
| credit_v3_qwen38_diagnostic | 2689 | 124 |

| Allocation | Lock seconds | Cap seconds |
|---|---:|---:|
| A2 | 95 | 1800 |
| Stage B | 3505 | 28800 |
| C4 | 0 | 3600 |
| Diagnostic | 2689 | 2700 |

## Dispatch outcome

The author held the remaining Stage B cells after Stage A2. The diagnostic exited 124.

A stale Qwen C3 ticket took the lock after the diagnostic. The job was stopped before it saved a rollout batch.
