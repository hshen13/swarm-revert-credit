# OURS v2 smoke

Amendments 07 and 07a used 10.508 of 11 GPU-hours.
Per-cell inputs, hashes and measurements are in [report_data.json](results/report_data.json).

## S2 protocol

| Base | Dataset | B | Items | EM | reference: one agent EM | K counts | Card parse | Final parse | Redo | Swarm tok/s | reference: one agent tok/s | Time ratio (mixed batching) | Predicted ratio |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|---:|
| qwen35_9b | musique | 16 | 50 | 0.22 [0.1195, 0.34] | 0.44 [0.3, 0.58] | 4=50 | 0.9691 | 0.98 | 0.94 | 362.4 [274.6, 388], 3 repeats | 628.5 [605.7, 670.5], 3 repeats | 0.1076 [0.08486, 0.1093], 3 repeats | 1.136 |
| qwen35_9b | musique | 4 | 50 | 0.2 [0.1, 0.32] | 0.46 [0.32, 0.6] | 4=50 | 0.9722 | 0.98 | 0.98 | 134.5 [119, 187.4], 3 repeats | 740.6 [684.8, 855.3], 3 repeats | 0.1489 [0.1172, 0.1627], 3 repeats | 1.374 |
| qwen35_9b | musique | 8 | 50 | 0.16 [0.06, 0.26] | 0.46 [0.32, 0.6] | 4=50 | 0.9617 | 1 | 0.96 | 190.3 [181.2, 255.9], 3 repeats | 612.8 [586, 616.9], 3 repeats | 0.1121 [0.0972, 0.1409], 3 repeats | 1.405 |
| qwen35_9b | AIME26 | 16 | 8 | 0.625 [0.25, 0.875] | 0.625 [0.25, 0.875] | 1=2, 3=3, 4=1, 5=2 | 0.9279 | 0.875 | 0.625 | 317.3 [281.5, 389.9], 3 repeats | 241.5 [177, 268.1], 3 repeats | 0.4795 [0.3885, 0.7444], 3 repeats | 0.7281 |
| qwen35_9b | HMMT26 | 16 | 8 | 0.75 [0.375, 1] | 0.75 [0.375, 1] | 3=4, 4=3, 7=1 | 0.7917 | 0.75 | 0.125 | 270.8 [237.8, 350.9], 3 repeats | 246.4 [245.5, 279.4], 3 repeats | 0.4206 [0.3628, 0.4443], 3 repeats | 1.091 |
| qwen35_9b | arxivmath_training | 16 | 30 | 0.06667 [0, 0.1667] | 0.06667 [0, 0.1667] | 1=11, 2=1, 3=13, 4=5 | 0.8277 | 0.9333 | 0.1 | 282 [274.8, 291.3], 3 repeats | 570.7 [555.9, 608.4], 3 repeats | 0.2414 [0.2228, 0.2939], 3 repeats | 1.014 |
| qwen35_9b | livecodebench | 16 | 8 | 0.375 [0.125, 0.75] | 0.5 [0.125, 0.875] | 3=1, 4=2, 5=3, 7=1, 8=1 | 0.9722 | 0.75 | 0.125 | 290 [163.3, 321.4], 3 repeats | 201.1 [195.1, 213.5], 3 repeats | 0.9287 [0.3443, 1.545], 3 repeats | 0.5209 |
| gemma4_12b | musique | 16 | 50 | 0.36 [0.24, 0.5] | 0.54 [0.4, 0.68] | 4=50 | 0.9209 | 1 | 0.66 | 282.3 [280.1, 321.5], 3 repeats | 309.1 [301, 320.7], 3 repeats | 0.2146 [0.2095, 0.2411], 3 repeats | 1.37 |
| gemma4_12b | AIME26 | 16 | 8 | 0.375 [0.125, 0.75] | 0.75 [0.375, 1] | 1=8 | 0.7656 | 0.625 | 0 | 400.3 [369.6, 417.8], 3 repeats | 111.2 [109.6, 117.8], 3 repeats | 0.4215 [0.3547, 0.4534], 3 repeats | 0.5145 |
| gemma4_12b | HMMT26 | 16 | 8 | 0.5 [0.125, 0.875] | 0.75 [0.375, 1] | 1=8 | 0.7109 | 1 | 0 | 422.5 [359.3, 455.2], 3 repeats | 139.4 [138.5, 172.5], 3 repeats | 0.4383 [0.3899, 0.4914], 3 repeats | 0.6551 |
| gemma4_12b | arxivmath_training | 16 | 30 | 0.1667 [0.03333, 0.3] | 0.1667 [0.03333, 0.3] | 1=30 | 0.9729 | 0.9667 | 0 | 437.7 [436.9, 456.1], 3 repeats | 204.1 [159, 229.3], 3 repeats | 0.2571 [0.1653, 0.2576], 3 repeats | 0.6558 |
| gemma4_12b | livecodebench | 16 | 8 | 0.875 [0.625, 1] | 0.875 [0.625, 1] | 1=8 | 0.2188 | 1 | 0 | 355.5 [341.7, 412.4], 3 repeats | 240.4 [182.8, 242.3], 3 repeats | 0.1735 [0.1264, 0.1925], 3 repeats | 0.4091 |

Width two is ineligible on T1 because the task uses four evidence shares.
A28 uses any prefix hit for the S2 plumbing gate. Reuse of sampled attempt tokens is measured separately.

### qwen35_9b / musique / B=16

Mean part rounds 1.94. Sigma 0.9909. Width ratios 16=1.305 [1.207, 1.372], 3 repeats.
Swarm seconds per task 6.793 [6.345, 8.73], 3 repeats. reference: one agent seconds per task 0.7408 [0.6824, 0.7424], 3 repeats.
Model loading took 50.77 seconds.
Paired EM difference -0.22 [-0.36, -0.08].
Probe cache hit 1. Hits past the original part prompt 0.07957. Mean fraction of the attempt prefix cached 0.6885. Cache block size 528 tokens.
Part cut 0.02899. Merge cut 0.02. Cards clipped 0. Reference parse 0.72. Mean distinct attempts per part 7.76. Plan status {'given': 50}.

| Phase | Calls | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| parts:1 | 800 | 770124 | 408672 | 62450 | 117.9 |
| parts:2 | 752 | 711228 | 506880 | 55923 | 107.6 |
| check | 3104 | 3281706 | 2233968 | 3104 | 99.84 |
| merge | 50 | 32040 | 0 | 1596 | 11.86 |
| reference: one agent | 50 | 128871 | 0 | 24889 | 37.12 |
| separate_judge | 400 | 61096 | 0 | 400 | 7.345 |

| Saved pilot row | Matched items | EM | Completion tokens | Mean episode seconds |
|---|---:|---:|---:|---:|
| [I0](results/pilot/seed/qwen35_9b/musique/I0.json) | 50 | 0.32 | 419 | 41.2 |
| [I0-think-long](results/pilot/seed/qwen35_9b/musique/I0-think-long.json) | 50 | 0.52 | 193943 | 541.4 |
| [I1](results/pilot/seed/qwen35_9b/musique/I1.json) | 50 | 0.32 | 5756 | 69.49 |
| [I5](results/pilot/seed/qwen35_9b/musique/I5_a.json) | 50 | 0.24 | 58564 | 316.1 |

### qwen35_9b / musique / B=4

Mean part rounds 1.98. Sigma 0.4302. Width ratios 4=1.253 [1.25, 1.292], 3 repeats.
Swarm seconds per task 4.958 [3.53, 5.61], 3 repeats. reference: one agent seconds per task 0.6577 [0.5744, 0.7383], 3 repeats.
Model loading took 62.22 seconds.
Paired EM difference -0.26 [-0.4, -0.12].
Probe cache hit 1. Hits past the original part prompt 0.07828. Mean fraction of the attempt prefix cached 0.6875. Cache block size 528 tokens.
Part cut 0.02273. Merge cut 0.02. Cards clipped 0. Reference parse 0.74. Mean distinct attempts per part 1.98. Plan status {'given': 50}.

| Phase | Calls | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| parts:1 | 200 | 192531 | 0 | 15798 | 78.55 |
| parts:2 | 196 | 185215 | 132000 | 14539 | 66.26 |
| check | 792 | 837154 | 569184 | 792 | 21.73 |
| merge | 50 | 31393 | 0 | 1949 | 9.415 |
| reference: one agent | 50 | 128871 | 0 | 24566 | 28.72 |

| Saved pilot row | Matched items | EM | Completion tokens | Mean episode seconds |
|---|---:|---:|---:|---:|
| [I0](results/pilot/seed/qwen35_9b/musique/I0.json) | 50 | 0.32 | 419 | 41.2 |
| [I0-think-long](results/pilot/seed/qwen35_9b/musique/I0-think-long.json) | 50 | 0.52 | 193943 | 541.4 |
| [I1](results/pilot/seed/qwen35_9b/musique/I1.json) | 50 | 0.32 | 5756 | 69.49 |
| [I5](results/pilot/seed/qwen35_9b/musique/I5_a.json) | 50 | 0.24 | 58564 | 316.1 |

### qwen35_9b / musique / B=8

Mean part rounds 1.96. Sigma 0.5233. Width ratios 8=1.186 [1.151, 1.219], 3 repeats.
Swarm seconds per task 6.655 [4.952, 7.017], 3 repeats. reference: one agent seconds per task 0.6978 [0.682, 0.746], 3 repeats.
Model loading took 81.46 seconds.
Paired EM difference -0.3 [-0.42, -0.18].
Probe cache hit 1. Hits past the original part prompt 0.07717. Mean fraction of the attempt prefix cached 0.6851. Cache block size 528 tokens.
Part cut 0.03699. Merge cut 0. Cards clipped 0. Reference parse 0.82. Mean distinct attempts per part 3.92. Plan status {'given': 50}.

| Phase | Calls | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| parts:1 | 400 | 385062 | 136224 | 31374 | 96.63 |
| parts:2 | 384 | 362046 | 256608 | 29095 | 98.12 |
| check | 1568 | 1656706 | 1122000 | 1568 | 45.02 |
| merge | 50 | 31843 | 0 | 1329 | 5.937 |
| reference: one agent | 50 | 128871 | 0 | 21378 | 34.89 |

| Saved pilot row | Matched items | EM | Completion tokens | Mean episode seconds |
|---|---:|---:|---:|---:|
| [I0](results/pilot/seed/qwen35_9b/musique/I0.json) | 50 | 0.32 | 419 | 41.2 |
| [I0-think-long](results/pilot/seed/qwen35_9b/musique/I0-think-long.json) | 50 | 0.52 | 193943 | 541.4 |
| [I1](results/pilot/seed/qwen35_9b/musique/I1.json) | 50 | 0.32 | 5756 | 69.49 |
| [I5](results/pilot/seed/qwen35_9b/musique/I5_a.json) | 50 | 0.24 | 58564 | 316.1 |

### qwen35_9b / AIME26 / B=16

Mean part rounds 1.625. Sigma 1.656. Width ratios 16=1.622 [1.579, 1.631], 3 repeats.
Swarm seconds per task 74.59 [55.23, 75.22], 3 repeats. reference: one agent seconds per task 28.98 [26.48, 56], 3 repeats.
Model loading took 73 seconds.
Paired EM difference 0 [-0.375, 0.375].
Probe cache hit 0.7418. Hits past the original part prompt 0.3152. Mean fraction of the attempt prefix cached 0.4611. Cache block size 528 tokens.
Part cut 0.06731. Merge cut 0.25. Cards clipped 0. Reference parse 1. Mean distinct attempts per part 8.32. Plan status {'fallback': 2, 'parsed': 6}.

| Phase | Calls | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| plan | 19 | 4523 | 0 | 8183 | 22.18 |
| parts:1 | 128 | 62361 | 26928 | 80138 | 156.8 |
| parts:2 | 80 | 42384 | 25344 | 40996 | 84.86 |
| check | 368 | 431032 | 211200 | 368 | 18.02 |
| merge | 8 | 8837 | 528 | 42583 | 159.8 |
| reference: one agent | 8 | 3674 | 528 | 56800 | 211.8 |
| separate_judge | 352 | 140019 | 0 | 352 | 12.68 |

Checker counts {'merge': {'answers': 8, 'timeout': 0, 'crash': 0, 'kill': 0}, 'reference': {'answers': 8, 'timeout': 0, 'crash': 0, 'kill': 0}}.

| Saved pilot row | Matched items | EM | Completion tokens | Mean episode seconds |
|---|---:|---:|---:|---:|
| I0 | pending | | | |
| I0-think-long | pending | | | |
| I1 | pending | | | |
| I5 | pending | | | |

### qwen35_9b / HMMT26 / B=16

Mean part rounds 1.125. Sigma 1.594. Width ratios 16=1.741 [1.728, 1.767], 3 repeats.
Swarm seconds per task 66.56 [54.61, 73.86], 3 repeats. reference: one agent seconds per task 24.26 [24.15, 31.07], 3 repeats.
Model loading took 69.21 seconds.
Paired EM difference 0 [0, 0].
Probe cache hit 0.862. Hits past the original part prompt 0.4531. Mean fraction of the attempt prefix cached 0.5903. Cache block size 528 tokens.
Part cut 0.1875. Merge cut 0.25. Cards clipped 0. Reference parse 1. Mean distinct attempts per part 4.645. Plan status {'parsed': 8}.

| Phase | Calls | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| plan | 12 | 2581 | 0 | 5064 | 20.4 |
| parts:1 | 128 | 73518 | 31680 | 88221 | 210.2 |
| parts:2 | 16 | 13296 | 8448 | 7097 | 32.4 |
| check | 384 | 502376 | 295680 | 384 | 18.69 |
| merge | 8 | 8252 | 1056 | 52538 | 154.3 |
| reference: one agent | 8 | 4311 | 1056 | 54230 | 194.1 |

Checker counts {'merge': {'answers': 8, 'timeout': 0, 'crash': 0, 'kill': 0}, 'reference': {'answers': 8, 'timeout': 0, 'crash': 0, 'kill': 0}}.

| Saved pilot row | Matched items | EM | Completion tokens | Mean episode seconds |
|---|---:|---:|---:|---:|
| I0 | pending | | | |
| I0-think-long | pending | | | |
| I1 | pending | | | |
| I5 | pending | | | |

### qwen35_9b / arxivmath_training / B=16

Mean part rounds 1.1. Sigma 0.6543. Width ratios 16=1.556 [1.544, 1.585], 3 repeats.
Swarm seconds per task 44.86 [43.29, 51.76], 3 repeats. reference: one agent seconds per task 11.53 [10.83, 12.72], 3 repeats.
Model loading took 66.86 seconds.
Paired EM difference 0 [-0.1, 0.1].
Probe cache hit 0.7161. Hits past the original part prompt 0.3176. Mean fraction of the attempt prefix cached 0.4736. Cache block size 528 tokens.
Part cut 0.1458. Merge cut 0.06667. Cards clipped 0. Reference parse 0.9667. Mean distinct attempts per part 7.333. Plan status {'parsed': 19, 'fallback': 11}.

| Phase | Calls | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| plan | 63 | 16473 | 0 | 37036 | 126.4 |
| parts:1 | 480 | 224571 | 89232 | 304632 | 1052 |
| parts:2 | 48 | 27760 | 16896 | 46915 | 114 |
| check | 1099 | 1333185 | 663696 | 1099 | 74.14 |
| merge | 30 | 24126 | 3696 | 48122 | 181.1 |
| reference: one agent | 30 | 13257 | 3696 | 210489 | 346 |

Checker counts {'merge': {'answers': 30, 'timeout': 0, 'crash': 0, 'kill': 0}, 'reference': {'answers': 30, 'timeout': 0, 'crash': 0, 'kill': 0}}.

| Saved pilot row | Matched items | EM | Completion tokens | Mean episode seconds |
|---|---:|---:|---:|---:|
| [I0](results/pilot/seed/qwen35_9b/arxivmath_training/I0.json) | 30 | 0.1333 | 187521 | 674.4 |
| [I0-think-long](results/pilot/seed/qwen35_9b/arxivmath_training/I0-think-long.json) | 30 | 0 | 245760 | 917.2 |
| [I1](results/pilot/seed/qwen35_9b/arxivmath_training/I1.json) | 30 | 0.1667 | 2455669 | 588.1 |
| [I5](results/pilot/seed/qwen35_9b/arxivmath_training/I5_a.json) | 30 | 0.2 | 665515 | 3614 |

### qwen35_9b / livecodebench / B=16

Mean part rounds 1.125. Sigma 7.998. Width ratios 16=1.636 [1.603, 1.666], 3 repeats.
Swarm seconds per task 24.08 [15.21, 42.18], 3 repeats. reference: one agent seconds per task 22.37 [14.52, 23.5], 3 repeats.
Model loading took 49.65 seconds.
Paired EM difference -0.125 [-0.375, 0].
Probe cache hit 0.9896. Hits past the original part prompt 0.2701. Mean fraction of the attempt prefix cached 0.7691. Cache block size 528 tokens.
Part cut 0.01389. Merge cut 0.25. Cards clipped 0. Reference parse 0.75. Mean distinct attempts per part 3.512. Plan status {'parsed': 8}.

| Phase | Calls | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| plan | 12 | 7587 | 1056 | 6837 | 26.31 |
| parts:1 | 128 | 148624 | 107712 | 20803 | 31.24 |
| parts:2 | 16 | 22456 | 16896 | 4620 | 7.288 |
| check | 385 | 527460 | 401280 | 385 | 10.63 |
| merge | 8 | 14825 | 6336 | 23218 | 117.1 |
| reference: one agent | 8 | 8879 | 6336 | 34902 | 178.9 |
| separate_judge | 384 | 291970 | 173184 | 384 | 12.76 |

| Saved pilot row | Matched items | EM | Completion tokens | Mean episode seconds |
|---|---:|---:|---:|---:|
| I0 | pending | | | |
| I0-think-long | pending | | | |
| I1 | pending | | | |
| I5 | pending | | | |

### gemma4_12b / musique / B=16

Mean part rounds 1.66. Sigma 0.7412. Width ratios 16=1.312 [1.311, 1.313], 3 repeats.
Swarm seconds per task 7.184 [6.209, 7.429], 3 repeats. reference: one agent seconds per task 1.541 [1.497, 1.557], 3 repeats.
Model loading took 58.6 seconds.
Paired EM difference -0.18 [-0.28, -0.08].
Probe cache hit 0.9748. Hits past the original part prompt 0.487. Mean fraction of the attempt prefix cached 0.8787. Cache block size 16 tokens.
Part cut 0.07907. Merge cut 0. Cards clipped 0. Reference parse 0.96. Mean distinct attempts per part 6.23. Plan status {'given': 50}.

| Phase | Calls | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| parts:1 | 800 | 761460 | 587584 | 55087 | 145.7 |
| parts:2 | 528 | 468184 | 429248 | 30382 | 79.35 |
| check | 2663 | 2708480 | 2299904 | 2663 | 61.41 |
| merge | 50 | 27837 | 8192 | 11690 | 22 |
| reference: one agent | 50 | 126355 | 0 | 22532 | 74.87 |
| separate_judge | 409 | 51288 | 17792 | 409 | 6.658 |

| Saved pilot row | Matched items | EM | Completion tokens | Mean episode seconds |
|---|---:|---:|---:|---:|
| I0 | pending | | | |
| I0-think-long | pending | | | |
| I1 | pending | | | |
| I5 | pending | | | |

### gemma4_12b / AIME26 / B=16

Mean part rounds 1. Sigma 0.7215. Width ratios 16=1.222 [1.217, 1.233], 3 repeats.
Swarm seconds per task 61.67 [57.46, 72.6], 3 repeats. reference: one agent seconds per task 26 [25.75, 26.05], 3 repeats.
Model loading took 215 seconds.
Paired EM difference -0.375 [-0.75, -0.125].
Probe cache hit 1. Hits past the original part prompt 0.05469. Mean fraction of the attempt prefix cached 0.1582. Cache block size 16 tokens.
Part cut 0.2344. Merge cut 0.375. Cards clipped 0. Reference parse 0.875. Mean distinct attempts per part 16. Plan status {'fallback': 8}.

| Phase | Calls | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| plan | 24 | 5829 | 3456 | 14296 | 51.69 |
| parts:1 | 128 | 31856 | 26816 | 171232 | 336.9 |
| check | 128 | 206032 | 29120 | 128 | 23.35 |
| merge | 8 | 2659 | 1280 | 29005 | 168 |
| reference: one agent | 8 | 1903 | 1280 | 24277 | 206 |
| separate_judge | 128 | 34689 | 18048 | 128 | 3.139 |

Checker counts {'merge': {'answers': 8, 'timeout': 0, 'crash': 0, 'kill': 0}, 'reference': {'answers': 8, 'timeout': 0, 'crash': 0, 'kill': 0}}.

| Saved pilot row | Matched items | EM | Completion tokens | Mean episode seconds |
|---|---:|---:|---:|---:|
| I0 | pending | | | |
| I0-think-long | pending | | | |
| I1 | pending | | | |
| I5 | pending | | | |

### gemma4_12b / HMMT26 / B=16

Mean part rounds 1. Sigma 0.3082. Width ratios 16=1.218 [1.202, 1.227], 3 repeats.
Swarm seconds per task 59.53 [53.24, 67.84], 3 repeats. reference: one agent seconds per task 26.16 [26.09, 26.45], 3 repeats.
Model loading took 54.04 seconds.
Paired EM difference -0.25 [-0.625, 0].
Probe cache hit 1. Hits past the original part prompt 0.2266. Mean fraction of the attempt prefix cached 0.1552. Cache block size 16 tokens.
Part cut 0.2891. Merge cut 0. Cards clipped 0. Reference parse 0.875. Mean distinct attempts per part 16. Plan status {'fallback': 8}.

| Phase | Calls | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| plan | 24 | 5091 | 2816 | 11774 | 44.47 |
| parts:1 | 128 | 27920 | 22784 | 173950 | 324.8 |
| check | 128 | 204814 | 26112 | 128 | 23.66 |
| merge | 8 | 2393 | 960 | 8012 | 31.98 |
| reference: one agent | 8 | 1657 | 960 | 28979 | 209.3 |
| separate_judge | 72 | 12410 | 6976 | 72 | 1.358 |

Checker counts {'merge': {'answers': 8, 'timeout': 0, 'crash': 0, 'kill': 0}, 'reference': {'answers': 8, 'timeout': 0, 'crash': 0, 'kill': 0}}.

| Saved pilot row | Matched items | EM | Completion tokens | Mean episode seconds |
|---|---:|---:|---:|---:|
| I0 | pending | | | |
| I0-think-long | pending | | | |
| I1 | pending | | | |
| I5 | pending | | | |

### gemma4_12b / arxivmath_training / B=16

Mean part rounds 1. Sigma 0.3169. Width ratios 16=1.208 [1.189, 1.219], 3 repeats.
Swarm seconds per task 27.51 [26.26, 27.94], 3 repeats. reference: one agent seconds per task 7.086 [4.339, 7.184], 3 repeats.
Model loading took 59.17 seconds.
Paired EM difference 0 [-0.1333, 0.1333].
Probe cache hit 0.9646. Hits past the original part prompt 0.3563. Mean fraction of the attempt prefix cached 0.3012. Cache block size 16 tokens.
Part cut 0.02708. Merge cut 0. Cards clipped 0. Reference parse 0.9667. Mean distinct attempts per part 16. Plan status {'fallback': 30}.

| Phase | Calls | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| plan | 90 | 23328 | 13440 | 51326 | 95.26 |
| parts:1 | 480 | 127296 | 107712 | 297815 | 634.2 |
| check | 480 | 436151 | 117760 | 480 | 40.33 |
| merge | 30 | 10130 | 2688 | 16656 | 65.42 |
| reference: one agent | 30 | 7626 | 4992 | 43995 | 215.5 |

Checker counts {'merge': {'answers': 30, 'timeout': 0, 'crash': 0, 'kill': 0}, 'reference': {'answers': 30, 'timeout': 0, 'crash': 0, 'kill': 0}}.

| Saved pilot row | Matched items | EM | Completion tokens | Mean episode seconds |
|---|---:|---:|---:|---:|
| I0 | pending | | | |
| I0-think-long | pending | | | |
| I1 | pending | | | |
| I5 | pending | | | |

### gemma4_12b / livecodebench / B=16

Mean part rounds 1. Sigma 1.228. Width ratios 16=1.216 [1.216, 1.241], 3 repeats.
Swarm seconds per task 29.21 [25.07, 30.43], 3 repeats. reference: one agent seconds per task 4.827 [3.693, 5.281], 3 repeats.
Model loading took 73.27 seconds.
Paired EM difference 0 [0, 0].
Probe cache hit 1. Hits past the original part prompt 0.375. Mean fraction of the attempt prefix cached 0.5521. Cache block size 16 tokens.
Part cut 0.7812. Merge cut 0. Cards clipped 0. Reference parse 1. Mean distinct attempts per part 16. Plan status {'fallback': 8}.

| Phase | Calls | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |
|---|---:|---:|---:|---:|---:|
| plan | 24 | 15717 | 9984 | 12174 | 62.69 |
| parts:1 | 128 | 84592 | 79104 | 62873 | 89.87 |
| check | 128 | 150409 | 82944 | 128 | 9.032 |
| merge | 8 | 5686 | 4544 | 7539 | 38.67 |
| reference: one agent | 8 | 5055 | 4544 | 9356 | 38.62 |
| separate_judge | 128 | 82222 | 70272 | 128 | 2.469 |

| Saved pilot row | Matched items | EM | Completion tokens | Mean episode seconds |
|---|---:|---:|---:|---:|
| I0 | pending | | | |
| I0-think-long | pending | | | |
| I1 | pending | | | |
| I5 | pending | | | |

## Amendment 07c saved-rollout analysis

### Where T1 loses

The first attempt is the earliest slot for each hop-bearing part. A right card contains the registered hop entity or answer under normalized string matching.

| Base | Hop parts | Right first | Right kept | Right at least once | Right attempts passing s0 ≥ 0.5 | Wrong attempts passing s0 ≥ 0.5 | Right by round |
|---|---:|---:|---:|---:|---:|---:|---|
| qwen35_9b | 116 | 0.5517 | 0.5776 | 0.75 | 0.3994 (348) | 0.1365 (381) | 1: 0.5603 (464), 2: 0.3321 (265) |
| gemma4_12b | 116 | 0.681 | 0.75 | 0.7845 | 0.9313 (335) | 0.323 (226) | 1: 0.6961 (464), 2: 0.1237 (97) |

| Base | Hop parts with right kept cards | Tasks | Merge EM | reference: one agent EM |
|---|---|---:|---:|---:|
| qwen35_9b | All | 19 | 0.2632 | 0.5263 |
| qwen35_9b | Other tasks | 31 | 0.1935 | 0.3871 |
| gemma4_12b | All | 27 | 0.5926 | 0.7407 |
| gemma4_12b | Other tasks | 23 | 0.08696 | 0.3043 |

### Plan parse failures

Counts cover failed plan calls across saved repeats, including retries. The Qwen rows cover fallback tasks. The Gemma rows cover all tasks. Cut takes precedence and the part delimiter is a JSON array.

| Base | Dataset | Task runs | Failed calls | Cut at cap | No part delimiter | Missing acceptance questions | More parts than B | Other |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| qwen35_9b | AIME26 | 10 | 30 | 0 | 0 | 0 | 0 | 30 |
| qwen35_9b | HMMT26 | 2 | 6 | 0 | 0 | 0 | 0 | 6 |
| qwen35_9b | arxivmath_training | 34 | 102 | 1 | 0 | 0 | 0 | 101 |
| qwen35_9b | livecodebench | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| gemma4_12b | AIME26 | 24 | 72 | 0 | 0 | 0 | 0 | 72 |
| gemma4_12b | HMMT26 | 24 | 72 | 0 | 0 | 0 | 0 | 72 |
| gemma4_12b | arxivmath_training | 90 | 270 | 0 | 0 | 0 | 0 | 270 |
| gemma4_12b | livecodebench | 24 | 72 | 0 | 0 | 0 | 0 | 72 |

### Serial token share

| Base | Dataset | B | Plan and merge tokens | Reference tokens | Plan and merge / reference | Merge tokens per task |
|---|---|---:|---:|---:|---:|---:|
| qwen35_9b | musique | 16 | 1596 | 24889 | 0.06412 | 31.92 |
| qwen35_9b | musique | 4 | 1949 | 24566 | 0.07934 | 38.98 |
| qwen35_9b | musique | 8 | 1329 | 21378 | 0.06217 | 26.58 |
| qwen35_9b | AIME26 | 16 | 50766 | 56800 | 0.8938 | 5323 |
| qwen35_9b | HMMT26 | 16 | 57602 | 54230 | 1.062 | 6567 |
| qwen35_9b | arxivmath_training | 16 | 85158 | 210489 | 0.4046 | 1604 |
| qwen35_9b | livecodebench | 16 | 30055 | 34902 | 0.8611 | 2902 |
| gemma4_12b | musique | 16 | 11690 | 22532 | 0.5188 | 233.8 |
| gemma4_12b | AIME26 | 16 | 43301 | 24277 | 1.784 | 3626 |
| gemma4_12b | HMMT26 | 16 | 19786 | 28979 | 0.6828 | 1002 |
| gemma4_12b | arxivmath_training | 16 | 67982 | 43995 | 1.545 | 555.2 |
| gemma4_12b | livecodebench | 16 | 19713 | 9356 | 2.107 | 942.4 |

### Matched timing

Amendment 07c used 1.483 of 1.5 GPU-hours.
The saturated reference is copied from repeat 0. The serial reference replays those exact input IDs, caps and seeds. Each serial arm starts with a cleared prefix cache. The swarm uses the saved seeds, caps and prompt construction. Newly sampled plans and cards can change downstream prompts. The decode probe compares a 32-token burst at one versus 16 sequences per task in each mode.

| Base | Dataset | Mode | Items | Swarm EM (timing rerun) | Reference EM | Swarm tasks/h | Reference tasks/h | Reference / swarm time | K | g | E[R] | σ | K / (g × E[R] + σ) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen35_9b | musique | saturated | 50 | 0.14 | 0.44 | 896.9 | 4849 | 0.185 | 4 | 12.33 | 1.94 | 1.478 | 0.1575 |
| qwen35_9b | musique | serial | 50 | 0.18 | 0.44 | 431.2 | 548 | 0.7869 | 4 | 1.813 | 1.94 | 1.079 | 0.8701 |
| qwen35_9b | AIME26 | saturated | 8 | 0.5 | 0.625 | 130.2 | 136 | 0.9574 | 3.125 | 6.203 | 1.5 | 2.769 | 0.2588 |
| qwen35_9b | AIME26 | serial | 8 | 0.5 | 0.625 | 26.75 | 33.71 | 0.7935 | 2.875 | 1.992 | 1.375 | 2.981 | 0.5027 |
| gemma4_12b | musique | saturated | 50 | 0.34 | 0.54 | 980.6 | 2404 | 0.4079 | 4 | 6.096 | 1.7 | 2.085 | 0.3213 |
| gemma4_12b | musique | serial | 50 | 0.34 | 0.56 | 315.8 | 380.9 | 0.829 | 4 | 1.815 | 1.66 | 2.338 | 0.7475 |

| Base | Dataset | Swarm median s/task | Reference median s/task | Median ratio | Swarm mean s/task | Reference mean s/task | Mean ratio | Swarm tok/s | Reference tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen35_9b | musique | 8.491 | 4.439 | 0.5228 | 8.349 | 6.569 | 0.7869 | 294.8 | 71.28 |
| qwen35_9b | AIME26 | 157.1 | 119.1 | 0.7578 | 134.6 | 106.8 | 0.7935 | 135 | 67.47 |
| gemma4_12b | musique | 9.482 | 5.887 | 0.6209 | 11.4 | 9.45 | 0.829 | 178.4 | 50.38 |

| Base | Dataset | Mode | Plan seconds | Part round 1 seconds | Part round 2 seconds | Check seconds | Merge seconds | Reference seconds |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen35_9b | musique | saturated | 0 | 60.04 | 54.39 | 82.33 | 4.822 | 37.12 |
| qwen35_9b | musique | serial | 0 | 147.7 | 123.1 | 116.7 | 33.89 | 328.5 |
| qwen35_9b | AIME26 | saturated | 20.95 | 46.4 | 31.25 | 18.89 | 103.5 | 211.8 |
| qwen35_9b | AIME26 | serial | 145.3 | 241.4 | 98.24 | 24.46 | 566.3 | 854.4 |
| gemma4_12b | musique | saturated | 0 | 57.71 | 25.16 | 56.99 | 44.66 | 74.87 |
| gemma4_12b | musique | serial | 0 | 157.9 | 80.85 | 56.24 | 280 | 472.5 |

## S1 shared-prefix attention

### qwen35_9b

| Dtype | Prefixes | Suffixes per prefix | Max logit delta | Argmax matches |
|---|---:|---:|---:|---:|
| float32 | 20 | 8 | 3.576e-05 | 160 |
| bfloat16 | 20 | 8 | 0.25 | 157 |

| Method | Prefix tokens | Width | Seconds per step |
|---|---:|---:|---|
| shared | 2000 | 1 | 0.0546 [0.04983, 0.05627], 3 repeats |
| shared | 2000 | 2 | 0.04943 [0.04922, 0.05231], 3 repeats |
| shared | 2000 | 4 | 0.05497 [0.05227, 0.06238], 3 repeats |
| shared | 2000 | 8 | 0.06001 [0.05584, 0.06585], 3 repeats |
| shared | 2000 | 16 | 0.06304 [0.05799, 0.06695], 3 repeats |
| shared | 2000 | 32 | 0.06189 [0.05393, 0.07928], 3 repeats |
| shared | 2000 | 64 | 0.0777 [0.06472, 0.08311], 3 repeats |
| shared | 8000 | 1 | 0.06732 [0.05351, 0.08238], 3 repeats |
| shared | 8000 | 2 | 0.05468 [0.05332, 0.07314], 3 repeats |
| shared | 8000 | 4 | 0.05626 [0.0525, 0.0655], 3 repeats |
| shared | 8000 | 8 | 0.05442 [0.05163, 0.05611], 3 repeats |
| shared | 8000 | 16 | 0.05444 [0.05395, 0.06025], 3 repeats |
| shared | 8000 | 32 | 0.06519 [0.05596, 0.06946], 3 repeats |
| shared | 8000 | 64 | 0.05862 [0.05606, 0.06397], 3 repeats |
| stock | 2000 | 1 | 0.04713 [0.0465, 0.05475], 3 repeats |
| stock | 2000 | 2 | 0.05189 [0.04826, 0.0521], 3 repeats |
| stock | 2000 | 4 | 0.06113 [0.04729, 0.06463], 3 repeats |
| stock | 2000 | 8 | 0.05937 [0.05358, 0.06589], 3 repeats |
| stock | 2000 | 16 | 0.05852 [0.05734, 0.06446], 3 repeats |
| stock | 2000 | 32 | 0.05472 [0.05298, 0.06312], 3 repeats |
| stock | 2000 | 64 | 0.089 [0.08395, 0.09291], 3 repeats |
| stock | 8000 | 1 | 0.06795 [0.05795, 0.08013], 3 repeats |
| stock | 8000 | 2 | 0.06462 [0.05272, 0.0776], 3 repeats |
| stock | 8000 | 4 | 0.05541 [0.05216, 0.05781], 3 repeats |
| stock | 8000 | 8 | 0.05287 [0.05221, 0.0536], 3 repeats |
| stock | 8000 | 16 | 0.06907 [0.06905, 0.06986], 3 repeats |
| stock | 8000 | 32 | 0.1172 [0.1163, 0.1181], 3 repeats |
| stock | 8000 | 64 | GPU out of memory (1/3 successful repeats) |

stock fit on 13 cells gives intercept 0.05193, b×private coefficient 2.218e-07, and b×prefix coefficient 2.15e-07.

shared fit on 14 cells gives intercept 0.05586, b×private coefficient 1.534e-06, and b×prefix coefficient -3.875e-08.

stock at prefix 8000 ran out of memory at width [64]. Largest width with any successful repeat 64. Largest width with three successful repeats 32.

### gemma4_12b

| Dtype | Prefixes | Suffixes per prefix | Max logit delta | Argmax matches |
|---|---:|---:|---:|---:|
| float32 | 20 | 8 | 0.001295 | 160 |
| bfloat16 | 20 | 8 | 5.25 | 158 |

| Method | Prefix tokens | Width | Seconds per step |
|---|---:|---:|---|
| shared | 2000 | 1 | 0.119 [0.1066, 0.119], 3 repeats |
| shared | 2000 | 2 | 0.1057 [0.09969, 0.1165], 3 repeats |
| shared | 2000 | 4 | 0.1081 [0.09603, 0.1085], 3 repeats |
| shared | 2000 | 8 | 0.1034 [0.1031, 0.1078], 3 repeats |
| shared | 2000 | 16 | 0.1131 [0.113, 0.1203], 3 repeats |
| shared | 2000 | 32 | 0.1549 [0.1181, 0.1603], 3 repeats |
| shared | 2000 | 64 | 0.1255 [0.1111, 0.1265], 3 repeats |
| shared | 8000 | 1 | 0.1199 [0.1023, 0.1412], 3 repeats |
| shared | 8000 | 2 | 0.1055 [0.1038, 0.1136], 3 repeats |
| shared | 8000 | 4 | 0.1217 [0.1171, 0.1248], 3 repeats |
| shared | 8000 | 8 | 0.1097 [0.1005, 0.1157], 3 repeats |
| shared | 8000 | 16 | 0.136 [0.1219, 0.1433], 3 repeats |
| shared | 8000 | 32 | 0.1347 [0.1259, 0.1783], 3 repeats |
| shared | 8000 | 64 | 0.2629 [0.2222, 0.4271], 3 repeats |
| stock | 2000 | 1 | 0.09747 [0.09279, 0.118], 3 repeats |
| stock | 2000 | 2 | 0.09011 [0.0892, 0.09526], 3 repeats |
| stock | 2000 | 4 | 0.09194 [0.08985, 0.09701], 3 repeats |
| stock | 2000 | 8 | 0.09309 [0.09119, 0.09834], 3 repeats |
| stock | 2000 | 16 | 0.1104 [0.1103, 0.1118], 3 repeats |
| stock | 2000 | 32 | 0.2019 [0.1805, 0.222], 3 repeats |
| stock | 2000 | 64 | 0.3203 [0.3198, 0.3251], 3 repeats |
| stock | 8000 | 1 | 0.1018 [0.09481, 0.1048], 3 repeats |
| stock | 8000 | 2 | 0.09524 [0.09383, 0.1106], 3 repeats |
| stock | 8000 | 4 | 0.09715 [0.09316, 0.1272], 3 repeats |
| stock | 8000 | 8 | 0.13 [0.1297, 0.1308], 3 repeats |
| stock | 8000 | 16 | 0.2201 [0.2192, 0.2206], 3 repeats |
| stock | 8000 | 32 | 0.4046 [0.4008, 0.4096], 3 repeats |

stock fit on 13 cells gives intercept 0.07202, b×private coefficient 6.977e-06, and b×prefix coefficient 1.027e-06.

shared fit on 14 cells gives intercept 0.106, b×private coefficient 4.421e-08, and b×prefix coefficient 2.629e-07.

stock at prefix 8000 ran out of memory at width [64]. Largest width with any successful repeat 32. Largest width with three successful repeats 32.

## M2, M3 and S4

S4 values are scalar advantage-noise proxies.

### gemma4_12b_T1

Fitted weights [1.239, 0.04173, 0.09925], m=0.601, Brier 0.2245, constant Brier 0.2304. Optimizer convergence True.

| Bin | Items | Mean prediction | Observed accuracy |
|---|---:|---:|---:|
| 0 | 0 | pending | pending |
| 1 | 1 | 0.1735 | 0 |
| 2 | 10 | 0.2559 | 0.2 |
| 3 | 19 | 0.339 | 0.3684 |
| 4 | 20 | 0.4397 | 0.45 |
| 5 | 0 | pending | pending |
| 6 | 0 | pending | pending |
| 7 | 0 | pending | pending |
| 8 | 0 | pending | pending |
| 9 | 0 | pending | pending |

| Concurrent slots | Team variance | Residual square | Fitted c | At c=1 | At fitted c |
|---|---:|---:|---:|---:|---:|
| 16 | 0.2304 | 0.2245 | 0.3915 | 0.2246 | 0.2245 |

T1 part ROC AUC of s0 0.8902, fitted s 0.8869, and wrong parts passing 0.9899.

400 paired questions. Sign agreement 0.5275, Spearman 0.5242, probe seconds per check 6.536, and separate judge seconds per check 2.885.

### gemma4_12b_T2

Fitted weights [0.1181, 2.26], m=0.2609, Brier 0.1928, constant Brier 0.1928. Optimizer convergence True.

| Bin | Items | Mean prediction | Observed accuracy |
|---|---:|---:|---:|
| 0 | 0 | pending | pending |
| 1 | 0 | pending | pending |
| 2 | 46 | 0.2609 | 0.2609 |
| 3 | 0 | pending | pending |
| 4 | 0 | pending | pending |
| 5 | 0 | pending | pending |
| 6 | 0 | pending | pending |
| 7 | 0 | pending | pending |
| 8 | 0 | pending | pending |
| 9 | 0 | pending | pending |

| Concurrent slots | Team variance | Residual square | Fitted c | At c=1 | At fitted c |
|---|---:|---:|---:|---:|---:|
| 16 | 0.1928 | 0.1928 | -2.75e+09 | 0.1928 | 0.1928 |

200 paired questions. Sign agreement 0.51, Spearman 0.8226, probe seconds per check 10.71, and separate judge seconds per check 1.523.

### gemma4_12b_T4

Fitted weights [0.2636, 3.399], m=0.875, Brier 0.1094, constant Brier 0.1094. Optimizer convergence True.

| Bin | Items | Mean prediction | Observed accuracy |
|---|---:|---:|---:|
| 0 | 0 | pending | pending |
| 1 | 0 | pending | pending |
| 2 | 0 | pending | pending |
| 3 | 0 | pending | pending |
| 4 | 0 | pending | pending |
| 5 | 0 | pending | pending |
| 6 | 0 | pending | pending |
| 7 | 0 | pending | pending |
| 8 | 8 | 0.875 | 0.875 |
| 9 | 0 | pending | pending |

| Concurrent slots | Team variance | Residual square | Fitted c | At c=1 | At fitted c |
|---|---:|---:|---:|---:|---:|
| 16 | 0.1094 | 0.1094 | -1.571e+12 | 0.1094 | 0.1059 |

128 paired questions. Sign agreement 0.7812, Spearman 0.1609, probe seconds per check 5.483, and separate judge seconds per check 1.608.

### qwen35_9b_T1

Fitted weights [2.783, 0.5051, -0.69], m=0.4964, Brier 0.1639, constant Brier 0.1716. Optimizer convergence True.

| Bin | Items | Mean prediction | Observed accuracy |
|---|---:|---:|---:|
| 0 | 8 | 0.07315 | 0 |
| 1 | 12 | 0.1583 | 0.1667 |
| 2 | 19 | 0.2466 | 0.2632 |
| 3 | 11 | 0.3418 | 0.3636 |
| 4 | 0 | pending | pending |
| 5 | 0 | pending | pending |
| 6 | 0 | pending | pending |
| 7 | 0 | pending | pending |
| 8 | 0 | pending | pending |
| 9 | 0 | pending | pending |

| Concurrent slots | Team variance | Residual square | Fitted c | At c=1 | At fitted c |
|---|---:|---:|---:|---:|---:|
| 16 | 0.1716 | 0.1639 | 0.006344 | 0.166 | 0.1639 |

T1 part ROC AUC of s0 0.743, fitted s 0.6127, and wrong parts passing 0.8904.

400 paired questions. Sign agreement 0.8925, Spearman 0.8989, probe seconds per check 9.1, and separate judge seconds per check 3.308.

### qwen35_9b_T2

Fitted weights [4.337, -1.13, 2.926, 3.854], m=0.4548, Brier 0.1715, constant Brier 0.2027. Optimizer convergence True.

| Bin | Items | Mean prediction | Observed accuracy |
|---|---:|---:|---:|
| 0 | 9 | 0.02531 | 0 |
| 1 | 11 | 0.1448 | 0.1818 |
| 2 | 1 | 0.2474 | 0 |
| 3 | 4 | 0.3607 | 0.5 |
| 4 | 21 | 0.4516 | 0.4286 |
| 5 | 0 | pending | pending |
| 6 | 0 | pending | pending |
| 7 | 0 | pending | pending |
| 8 | 0 | pending | pending |
| 9 | 0 | pending | pending |

| Concurrent slots | Team variance | Residual square | Fitted c | At c=1 | At fitted c |
|---|---:|---:|---:|---:|---:|
| 16 | 0.2027 | 0.1715 | -0.6025 | 0.187 | 0.1807 |

352 paired questions. Sign agreement 0.7273, Spearman 0.8207, probe seconds per check 4.906, and separate judge seconds per check 5.76.

### qwen35_9b_T4

Fitted weights [-100.5, 60.61, -13.42, 14.56], m=0.75, Brier 0.09375, constant Brier 0.2344. Optimizer convergence True.

| Bin | Items | Mean prediction | Observed accuracy |
|---|---:|---:|---:|
| 0 | 4 | 3.5e-14 | 0 |
| 1 | 0 | pending | pending |
| 2 | 0 | pending | pending |
| 3 | 0 | pending | pending |
| 4 | 0 | pending | pending |
| 5 | 0 | pending | pending |
| 6 | 0 | pending | pending |
| 7 | 4 | 0.75 | 0.75 |
| 8 | 0 | pending | pending |
| 9 | 0 | pending | pending |

| Concurrent slots | Team variance | Residual square | Fitted c | At c=1 | At fitted c |
|---|---:|---:|---:|---:|---:|
| 16 | 0.2344 | 0.09375 | -1.459e-08 | 0.09147 | 0.0747 |

384 paired questions. Sign agreement 0.8932, Spearman 0.6718, probe seconds per check 4.557, and separate judge seconds per check 5.922.

The probe took more seconds per check than the separate judge in 4 of 6 measured cells.

## M7 merge prompt lookup

Speculation off 203.1 [187.7, 291.2], 3 repeats tok/s and on 141.3 [104.4, 142.3], 3 repeats tok/s.
Identical token outputs 54/150.

## S5 training

| Task | Update | Items | Tokens | Policy loss | Head NLL | Mean absolute log-probability delta | Max absolute log-probability delta | GPU update seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 | 1 | 32 | 72767 | -842.7 | 0.5303 | 0.01888 | 1.367 | 452.2 |
| T1 | 2 | 32 | 77624 | -4377 | 0.5968 | 0.01922 | 1.586 | 512.3 |
| T2 | 1 (before the fix) | 16 | 243525 | 5.37e+04 | 0.365 | 0.02017 | 58.39 | 345.2 |
| T2 | 2 (before the fix) | 16 | 178487 | 1.92e+04 | 0.4765 | 0.02167 | 47.61 | 204.9 |
| T4 | 1 (before the fix) | 16 | 108086 | 2.855e+04 | 0.9711 | 0.02317 | 46.29 | 295.5 |
| T4 | 2 (before the fix) | 16 | 71630 | 4.458e+04 | 1.386 | 0.02881 | 53.88 | 182.6 |

The largest log-probability deltas for T2 update 1, T2 update 2, T4 update 1, T4 update 2 occurred at the forced card closing delimiter. The serving sampler assigned those tokens probability one and the training replay used unmasked logits. The saved adapter evaluations used those updates.

### A28 forward-only replay

| Task | Update | Tokens replayed | Forced tokens | Mean absolute delta | Maximum absolute delta |
|---|---:|---:|---:|---:|---:|
| T1 | 1 | 72767 | 0 | 0.01888 | 1.367 |
| T1 | 2 | 77624 | 0 | 0.01922 | 1.586 |
| T2 | 1 | 243525 | 162 | 0.01188 | 0.9342 |
| T2 | 2 | 178487 | 144 | 0.01214 | 0.6669 |
| T4 | 1 | 108086 | 108 | 0.0118 | 2.367 |
| T4 | 2 | 71630 | 99 | 0.01198 | 1.104 |

The cache test scores the saved target token at its exact saved prefix. The dtype comparison uses the same Transformers PyTorch delta-rule reference in both precisions.

| T1 update | Problem | Action | Token position | Saved vLLM log p | Training BF16 log p | Reference BF16 log p | Reference FP32 log p | Cold vLLM log p (cached tokens) | Warm vLLM log p (cached tokens) | Exact chat IDs |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | musique:2hop__319398_55630 | part:1:1:3 | 10 | -2.37 | -3.737 | -3.325 | -3.469 | -3.251 (0) | -3.251 (528) | True |
| 1 | musique:3hop1__94154_247017_615062 | part:1:2:6 | 19 | -0.9056 | -2.045 | -1.186 | -0.9637 | -1.071 (0) | -1.071 (528) | True |
| 2 | musique:4hop3__31642_754527_8373_20507 | part:1:1:1 | 8 | -1.413 | -2.999 | -2.843 | -2.081 | -2.32 (0) | -2.32 (1056) | True |
| 2 | musique:2hop__71274_56026 | part:2:2:2 | 61 | -3.306 | -2.302 | -2.557 | -3.371 | -3.075 (0) | -3.075 (528) | True |

The chat template reproduced the full saved token sequence in 4/4 contexts. Cold and warm vLLM scores were identical in 4/4. The sampler used 0 custom logits processors. FP32 moved the reference closer in 3/4 contexts. Its mean distance from the rollout was 0.4726, versus 0.8541 in BF16. The isolated vLLM forwards differed from the live batch in 4/4 contexts. The targeted checks left the cause unresolved. The recorded T1 updates stand.

The reloaded T1 adapter scored 0.1875 EM and 0.2896 F1 on 16 development problems.

The reloaded T2 adapter scored 0.0625 EM and 0.0625 F1 on 16 development problems. This two-update smoke scores the adapter from before the fix.

The reloaded T4 adapter scored 0.125 EM and 0.125 F1 on 16 development problems. This two-update smoke scores the adapter from before the fix.

GPU out of memory (exit 1). Job log `logs/smoke_v2_qwen35_9b_T2_train_1.log`.

## T5 BrowseComp-Plus smoke

Amendment 08 used 2.008 of 4 GPU-hours.
All T5 tables use the registered local split. The accuracy judge is Qwen3.8-27B. The paper used GPT-4.1.
A document counts as opened when either retrieval tool returns a text window from it.

T5 link exited 124. Job log `logs/browsecomp_smoke_qwen35_9b_smoke_collect.log`.

T5 link exited 1. Job log `logs/browsecomp_smoke_qwen35_9b_smoke_judge.log`.

The Qwen policy saved repeat 0 before its time limit. I0-tool completed 30 queries and I6 completed 30. Batch wall time per completed query was 12.44 s for I0-tool and 163.5 s for I6.

The local run saved `data/browsecomp_plus/runs/qwen35_9b/smoke/repeat0.json`.
The per-query seconds span its first and last engine calls in the original batched rollout.

| Query ID | I0-tool seconds | Tool calls | Prompt tokens | Cached | Written | I6 seconds | Tool calls | Prompt tokens | Cached | Written |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1148` | 373.1 | 20 | 580829 | 520080 | 520 | 4906 | 144 | 2176277 | 1324224 | 10495 |
| `1242` | 2.258 | 0 | 271 | 0 | 39 | 4906 | 128 | 1868910 | 1147872 | 14794 |
| `950` | 2.258 | 0 | 315 | 0 | 74 | 4906 | 127 | 1816506 | 1090320 | 19605 |
| `333` | 373.1 | 20 | 588735 | 528000 | 664 | 4906 | 87 | 1322883 | 774048 | 11080 |
| `987` | 2.258 | 0 | 259 | 0 | 47 | 4906 | 95 | 1293144 | 775104 | 26097 |
| `843` | 2.258 | 0 | 289 | 0 | 31 | 4906 | 75 | 1084874 | 655248 | 9580 |
| `493` | 373.1 | 20 | 601282 | 538032 | 2659 | 4906 | 45 | 647464 | 363792 | 9356 |
| `783` | 2.258 | 0 | 273 | 0 | 36 | 4906 | 167 | 2616026 | 1647360 | 10387 |
| `442` | 2.258 | 0 | 361 | 0 | 52 | 4906 | 86 | 1162793 | 700128 | 17579 |
| `422` | 2.258 | 0 | 300 | 0 | 70 | 4906 | 60 | 840684 | 519552 | 10607 |
| `1036` | 2.258 | 0 | 283 | 0 | 51 | 4906 | 58 | 774634 | 465168 | 11994 |
| `223` | 373.1 | 20 | 591862 | 530112 | 568 | 4906 | 20 | 238127 | 106128 | 4256 |
| `181` | 373.1 | 20 | 526572 | 470976 | 704 | 4906 | 73 | 1101518 | 689568 | 4886 |
| `1126` | 2.258 | 0 | 291 | 0 | 34 | 4906 | 133 | 2001801 | 1213344 | 13110 |
| `1026` | 2.258 | 0 | 262 | 0 | 48 | 4906 | 37 | 470180 | 270336 | 3877 |
| `485` | 281.6 | 12 | 221756 | 184272 | 2730 | 4906 | 138 | 2125405 | 1309968 | 14144 |
| `1214` | 373.1 | 20 | 581224 | 520608 | 1047 | 4906 | 106 | 1597329 | 972048 | 17308 |
| `1158` | 2.258 | 0 | 284 | 0 | 56 | 4906 | 111 | 1691139 | 1036992 | 13388 |
| `1190` | 2.258 | 0 | 302 | 0 | 21 | 4906 | 55 | 768775 | 445632 | 13676 |
| `579` | 66.61 | 1 | 3289 | 0 | 2084 | 4906 | 118 | 1751500 | 1076064 | 7416 |
| `199` | 2.258 | 0 | 321 | 0 | 37 | 4906 | 47 | 687186 | 406560 | 16388 |
| `707` | 373.1 | 20 | 446061 | 397584 | 1252 | 4906 | 69 | 1072005 | 613008 | 31457 |
| `1139` | 2.258 | 0 | 324 | 0 | 44 | 4906 | 53 | 590457 | 373296 | 3656 |
| `869` | 2.258 | 0 | 257 | 0 | 47 | 4906 | 15 | 218654 | 79200 | 8391 |
| `834` | 2.258 | 0 | 267 | 0 | 28 | 4906 | 49 | 628957 | 359040 | 6565 |
| `725` | 2.258 | 0 | 298 | 0 | 39 | 4906 | 80 | 1225187 | 762960 | 14597 |
| `206` | 373.1 | 20 | 586032 | 525888 | 2557 | 4906 | 130 | 2026279 | 1232880 | 25382 |
| `134` | 373.1 | 20 | 581853 | 521136 | 900 | 4906 | 134 | 2055128 | 1258224 | 11515 |
| `810` | 373.1 | 20 | 584799 | 523776 | 791 | 4906 | 87 | 1291415 | 804672 | 9961 |
| `1061` | 2.258 | 0 | 256 | 0 | 33 | 4906 | 122 | 1880729 | 1158960 | 9579 |

BM25 used the query text on 100 development items.

| Relevance labels | Recall at 5 | Recall at 100 |
|---|---:|---:|
| evidence_docs | 0.04477 | 0.1231 |
| gold_docs | 0.057 | 0.1502 |
