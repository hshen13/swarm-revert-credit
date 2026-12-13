# I7 MuSiQue smoke

Amendment 09 used 1.534 of 3 GPU-hours across completed holds. The cells use development items 51–100 and one task at a time for timing.

The engine finished the readers already in flight when an answer arrived. Their outputs were logged and discarded. Task latency ends at the answerer’s last token. The timing fit and token and credit counts include completed reader sequences. The reader maxima plus answerer column sums the longest reader in each wave and all answerer tokens. The wave maxima column counts the answerer in its batch.

The I6 comparison counts each annotated hop separately in the scored v2 repeat. A hop is covered when its assigned share’s card contains a normalized alias for that hop. These recomputed I6 rates are the inputs to P1 and differ from the summary in the amendment background.

## qwen35_9b

| Row | Items | EM (95% CI) | F1 (95% CI) | Δ EM vs default | Δ F1 vs default | Median s/task | Mean s/task | Timed items | Parse share | Cut share |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|
| I7 B=2 | 50 | 0.08 [0.02, 0.16] | 0.158 [0.07667, 0.2507] | -0.38 [-0.52, -0.24] | -0.3366 [-0.4622, -0.2166] | 1.988 | 2.346 | 50 | 1 | 0.1155 |
| I7 B=4 | 50 | 0 [0, 0] | 0.08276 [0.03467, 0.139] | -0.46 [-0.6, -0.32] | -0.4119 [-0.5373, -0.2914] | 1.605 | 1.97 | 50 | 1 | 0.07635 |
| I7 B=8 | 50 | 0.14 [0.06, 0.24] | 0.175 [0.08167, 0.2817] | -0.32 [-0.4605, -0.18] | -0.3196 [-0.4641, -0.177] | 2.339 | 2.744 | 50 | 1 | 0.05371 |
| I7 B=16 | 50 | 0.22 [0.12, 0.34] | 0.291 [0.1776, 0.4122] | -0.24 [-0.4, -0.1] | -0.2036 [-0.3571, -0.05299] | 2.934 | 4.428 | 50 | 1 | 0.04096 |
| reference: one agent, no thinking | 50 | 0.28 [0.16, 0.4] | 0.3789 [0.2586, 0.5037] | -0.18 [-0.34, -0.02] | -0.1158 [-0.2463, 0.00859] | 0.3316 | 0.4334 | 50 | 1 | 0 |
| reference: one agent, default | 50 | 0.46 [0.32, 0.6] | 0.4946 [0.3635, 0.6283] | 0 [0, 0] | 0 [0, 0] | 4.821 | 8.22 | 50 | 0.74 | 0.28 |
| reference: one agent, long thinking | 50 | 0.48 [0.34, 0.62] | 0.5881 [0.463, 0.711] | 0.02 [-0.1, 0.14] | 0.09342 [0.008543, 0.1892] | 62.61 | 66.94 | 20 | 0.82 | 0.24 |

The GPU command exited 0. The detached wrapper exited 2.

| Row | First hop | Middle hop | Last hop | Posted wave counts (first / middle / last) | EM with all hops | EM on other items |
|---|---|---|---|---|---|---|
| I6 B=16 | 0.66 (33/50) | 0.4839 (15/31) | 0.58 (29/50) | — | — | — |
| I7 B=2 | 0.46 (23/50) | 0.4242 (14/33) | 0.16 (8/50) | w1=18, w2=4, w4=1 / w1=10, w2=4 / w1=6, w2=1, w4=1 | 0.5 (n=4) | 0.04348 (n=46) |
| I7 B=4 | 0.5 (25/50) | 0.3939 (13/33) | 0.16 (8/50) | w1=23, w2=2 / w1=11, w2=1, w3=1 / w1=6, w2=1, w3=1 | 0 (n=4) | 0 (n=46) |
| I7 B=8 | 0.54 (27/50) | 0.4242 (14/33) | 0.22 (11/50) | w1=21, w2=5, w4=1 / w1=14 / w1=8, w2=3 | 0.75 (n=4) | 0.08696 (n=46) |
| I7 B=16 | 0.42 (21/50) | 0.3333 (11/33) | 0.36 (18/50) | w1=19, w2=1, w3=1 / w1=8, w2=2, w4=1 / w1=15, w2=2, w4=1 | 0.5714 (n=7) | 0.1628 (n=43) |

| I7 width | Reader waves by count | Mean waves | Early stop share | Early EM | Card outputs | Posted | Format | Quote outside share | Answer outside quote | Duplicate | Valid cards discarded | NONE share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2=13, 3=12, 4=25 | 3.24 | 0.5 | 0.08 | 314 | 77 | 81 | 44 | 30 | 73 | 9 | 0.03086 |
| 4 | 2=26, 3=6, 4=18 | 2.84 | 0.64 | 0 | 532 | 94 | 147 | 182 | 23 | 71 | 15 | 0.06338 |
| 8 | 2=27, 3=11, 4=12 | 2.7 | 0.76 | 0.1579 | 1011 | 124 | 223 | 471 | 56 | 112 | 25 | 0.06389 |
| 16 | 2=26, 3=4, 4=20 | 2.88 | 0.6 | 0.2667 | 2059 | 191 | 450 | 1158 | 90 | 151 | 19 | 0.1063 |

The nonnegative timing fit used 641 waves (design rank 3). W = 0.01139 s per step, κ = 2.226e-07 s per context token per step, prefill = 0.0001402 s per uncached prompt token.

| I7 width | Prompt tokens | Cached tokens | Completion tokens | Reader maxima + answerer (median / mean) | Wave maxima (median / mean) | Predicted s/task (median / mean) | Mean predicted − observed s | Zero serial share | Time credit Pearson r |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| 2 | 482318 | 232848 | 13696 | 166.5 / 174.6 | 159 / 167 | 2.584 / 2.688 | 0.3426 | 0.6688 | 0.5906 |
| 4 | 473497 | 178992 | 19976 | 129.5 / 145.8 | 120 / 138 | 2.215 / 2.474 | 0.5034 | 0.8443 | 0.3816 |
| 8 | 570983 | 80784 | 36175 | 127 / 152.5 | 121.5 / 145.4 | 2.587 / 3.12 | 0.3758 | 0.9122 | 0.3146 |
| 16 | 916646 | 68112 | 67700 | 135.5 / 170.3 | 128 / 163.8 | 3.64 / 4.377 | -0.0502 | 0.9607 | 0.2411 |

| I7 width | Equal-EM speed ratio | Equal-time EM ratio | 1.5 × default EM |
|---|---|---|---:|
| 2 | 0.1668 (outside curve, nearest 0.3316 s / 0.28 EM) | 0.2309 | 0.69 |
| 4 | 0.2066 (outside curve, nearest 0.3316 s / 0.28 EM) | 0 | 0.69 |
| 8 | 0.1418 (outside curve, nearest 0.3316 s / 0.28 EM) | 0.3884 | 0.69 |
| 16 | 0.113 (outside curve, nearest 0.3316 s / 0.28 EM) | 0.5724 | 0.69 |

B=16 P1 FAIL (middle Δ -0.1505, last Δ -0.22). P2 FAIL (EM). P3 PASS (median seconds).

## gemma4_12b

| Row | Items | EM (95% CI) | F1 (95% CI) | Δ EM vs default | Δ F1 vs default | Median s/task | Mean s/task | Timed items | Parse share | Cut share |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|
| I7 B=4 | 50 | 0.22 [0.1195, 0.34] | 0.279 [0.1656, 0.4036] | -0.3 [-0.44, -0.16] | -0.4121 [-0.5467, -0.2779] | 2.7 | 3.156 | 50 | 0.74 | 0.1319 |
| I7 B=16 | 50 | 0.24 [0.12, 0.36] | 0.3097 [0.1897, 0.4351] | -0.28 [-0.42, -0.14] | -0.3814 [-0.5229, -0.2427] | 3.504 | 4.023 | 50 | 0.72 | 0.04823 |
| reference: one agent, no thinking | 50 | 0.62 [0.48, 0.76] | 0.7176 [0.6021, 0.8264] | 0.1 [0, 0.2] | 0.0265 [-0.04703, 0.09699] | 5.232 | 7.255 | 50 | 0.98 | 0.04 |
| reference: one agent, default | 50 | 0.52 [0.38, 0.66] | 0.6911 [0.5765, 0.8001] | 0 [0, 0] | 0 [0, 0] | 5.789 | 9.467 | 50 | 0.96 | 0.04 |
| reference: one agent, long thinking | 50 | 0.56 [0.42, 0.7] | 0.726 [0.614, 0.8323] | 0.04 [-0.06, 0.16] | 0.03492 [-0.05016, 0.1267] | 44.37 | 60.3 | 20 | 0.88 | 0.14 |

The no-thinking reference used the provisional I0 cap of 2048 tokens. Its P-1 cap was pending when Amendment 09 started.

| Row | First hop | Middle hop | Last hop | Posted wave counts (first / middle / last) | EM with all hops | EM on other items |
|---|---|---|---|---|---|---|
| I6 B=16 | 0.82 (41/50) | 0.6129 (19/31) | 0.72 (36/50) | — | — | — |
| I7 B=4 | 0.3 (15/50) | 0.3636 (12/33) | 0.34 (17/50) | w1=14, w3=1 / w1=12 / w1=15, w2=2 | 0.6667 (n=3) | 0.1915 (n=47) |
| I7 B=16 | 0.26 (13/50) | 0.4848 (16/33) | 0.4 (20/50) | w1=10, w2=1, w3=1, w4=1 / w1=14, w2=2 / w1=20 | 0.6 (n=5) | 0.2 (n=45) |

| I7 width | Reader waves by count | Mean waves | Early stop share | Early EM | Card outputs | Posted | Format | Quote outside share | Answer outside quote | Duplicate | Valid cards discarded | NONE share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2=25, 4=25 | 3 | 0.5 | 0.32 | 229 | 78 | 48 | 27 | 13 | 48 | 15 | 0.6183 |
| 16 | 2=24, 3=4, 4=22 | 2.96 | 0.56 | 0.3571 | 659 | 124 | 88 | 347 | 20 | 69 | 11 | 0.7217 |

The nonnegative timing fit used 340 waves (design rank 3). W = 0.02026 s per step, κ = 5.592e-07 s per context token per step, prefill = 0.0001165 s per uncached prompt token.

| I7 width | Prompt tokens | Cached tokens | Completion tokens | Reader maxima + answerer (median / mean) | Wave maxima (median / mean) | Predicted s/task (median / mean) | Mean predicted − observed s | Zero serial share | Time credit Pearson r |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| 4 | 495370 | 281536 | 13238 | 126 / 161.3 | 119 / 141.5 | 2.945 / 3.478 | 0.3224 | 0.8 | 0.5814 |
| 16 | 864056 | 427712 | 33146 | 133.5 / 166.8 | 128 / 145.8 | 3.54 / 4.132 | 0.1091 | 0.9554 | 0.3351 |

| I7 width | Equal-EM speed ratio | Equal-time EM ratio | 1.5 × default EM |
|---|---|---|---:|
| 4 | 2.144 (outside curve, nearest 5.789 s / 0.52 EM) | 0.3548 (outside curve, nearest 5.232 s / 0.62 EM) | 0.78 |
| 16 | 1.652 (outside curve, nearest 5.789 s / 0.52 EM) | 0.3871 (outside curve, nearest 5.232 s / 0.62 EM) | 0.78 |

B=16 P1 FAIL (middle Δ -0.1281, last Δ -0.32). P2 FAIL (EM). P3 PASS (median seconds).

Amendment 09a is held under A32.
