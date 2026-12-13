# I8″ keyed-relay smoke

A5 uses training-pool positions 1025–1152 in registered order. A4′ uses the first eligible posted card whose VALUE contains no gold hop alias. A40 selects Gemma’s donor from the same item’s Qwen A1″ K=16 board; the Qwen row uses its own A1′ board.

Accuracy differences subtract the named reference. Intervals resample problems 10,000 times. Answerer timing overlaps reader timing when they share a batch.

## qwen35_9b

Stage C parse gate (A1″, K=16) 1807/1824 (0.991). Passed at 90%.

| Cell | Tasks | EM | F1 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1/k16 | 50 | 0.200 [0.100, 0.320] | 0.301 [0.193, 0.416] | -0.260 [-0.400, -0.120] | -0.193 [-0.318, -0.069] | -0.020 [-0.160, 0.120] | 0.010 [-0.130, 0.148] |
| A1/k4 | 50 | 0.140 [0.060, 0.240] | 0.190 [0.094, 0.298] | -0.320 [-0.480, -0.160] | -0.305 [-0.459, -0.149] | 0.140 [0.060, 0.240] | 0.107 [-0.002, 0.225] |
| A3/k16 | 36 | 0.167 [0.056, 0.294] | 0.286 [0.164, 0.415] | -0.278 [-0.475, -0.081] | -0.206 [-0.373, -0.036] | -0.056 [-0.243, 0.125] | 0.004 [-0.179, 0.174] |

| Reference | Tasks | EM | F1 | Median seconds |
| --- | ---: | ---: | ---: | ---: |
| no_thinking | 50 | 0.280 [0.160, 0.400] | 0.379 [0.259, 0.504] | 0.332 |
| default | 50 | 0.460 [0.320, 0.600] | 0.495 [0.363, 0.628] | 4.821 |
| long_thinking | 50 | 0.480 [0.340, 0.620] | 0.588 [0.463, 0.711] | 62.612 |

| Cell | Last hop in wave 1 | Last hop by end | EM with last hop | EM without last hop | Parsed | Nonowner NONE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1/k16 | 7/50 (0.140) | 8/50 (0.160) | 7.0/8 (0.875) | 3.0/42 (0.071) | 1807/1824 (0.991) | 400/1531 (0.261) |
| A1/k4 | 5/50 (0.100) | 6/50 (0.120) | 4.0/6 (0.667) | 3.0/44 (0.068) | 346/348 (0.994) | 28/141 (0.199) |
| A3/k16 | 2/36 (0.056) | 5/36 (0.139) | 2.0/5 (0.400) | 4.0/31 (0.129) | 1146/1152 (0.995) | 219/965 (0.227) |

### A1/k16

Cache block requested 16, configured 528. KV group block sizes [528, 528, 528, 528]. Cached prompt tokens 47520/834666 (0.057). Reader caps reached 90.

Checks by condition. duplicate_pair 51, format 17, none 437, posted 268, sentence_not_located 976, value_equals_key 75.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 41/114 (0.360) | 22/114 (0.193) | 22/41 (0.537) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 41/114 (0.360) | 22/114 (0.193) | 22/41 (0.537) |
| first | wave1 | 24/50 (0.480) | 20/50 (0.400) | 20/24 (0.833) |
| first | wave2 | 15/49 (0.306) | 2/49 (0.041) | 2/15 (0.133) |
| first | wave3 | 1/12 (0.083) | 0/12 (0.000) | 0/1 (0.000) |
| first | wave4 | 1/3 (0.333) | 0/3 (0.000) | 0/1 (0.000) |
| middle | all | 24/75 (0.320) | 11/75 (0.147) | 11/24 (0.458) |
| middle | guided | 6/20 (0.300) | 0/20 (0.000) | 0/6 (0.000) |
| middle | blind | 18/55 (0.327) | 11/55 (0.200) | 11/18 (0.611) |
| middle | wave1 | 13/33 (0.394) | 11/33 (0.333) | 11/13 (0.846) |
| middle | wave2 | 10/33 (0.303) | 0/33 (0.000) | 0/10 (0.000) |
| middle | wave3 | 1/8 (0.125) | 0/8 (0.000) | 0/1 (0.000) |
| middle | wave4 | 0/1 (0.000) | 0/1 (0.000) | 0/0 (—) |
| last | all | 20/114 (0.175) | 8/114 (0.070) | 8/20 (0.400) |
| last | guided | 8/20 (0.400) | 1/20 (0.050) | 1/8 (0.125) |
| last | blind | 12/94 (0.128) | 7/94 (0.074) | 7/12 (0.583) |
| last | wave1 | 8/50 (0.160) | 7/50 (0.140) | 7/8 (0.875) |
| last | wave2 | 10/49 (0.204) | 1/49 (0.020) | 1/10 (0.100) |
| last | wave3 | 2/12 (0.167) | 0/12 (0.000) | 0/2 (0.000) |
| last | wave4 | 0/3 (0.000) | 0/3 (0.000) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 0/50 (0.000) | 0/0 (—) | 0/22 (0.000) |
| all | middle | 0/33 (0.000) | 0/0 (—) | 0/11 (0.000) |
| all | last | 5/50 (0.100) | 5/6 (0.833) | 5/8 (0.625) |
| all | earlier | 0/83 (0.000) | 0/0 (—) | 0/33 (0.000) |
| all | all | 5/133 (0.038) | 5/11 (0.455) | 5/41 (0.122) |
| last_present | first | 0/8 (0.000) | 0/0 (—) | 0/5 (0.000) |
| last_present | middle | 0/3 (0.000) | 0/0 (—) | 0/1 (0.000) |
| last_present | last | 5/8 (0.625) | 5/5 (1.000) | 5/8 (0.625) |
| last_present | earlier | 0/11 (0.000) | 0/0 (—) | 0/6 (0.000) |
| last_present | all | 5/19 (0.263) | 5/5 (1.000) | 5/14 (0.357) |
| last_absent | first | 0/42 (0.000) | 0/0 (—) | 0/17 (0.000) |
| last_absent | middle | 0/30 (0.000) | 0/0 (—) | 0/10 (0.000) |
| last_absent | last | 0/42 (0.000) | 0/1 (0.000) | 0/0 (—) |
| last_absent | earlier | 0/72 (0.000) | 0/0 (—) | 0/27 (0.000) |
| last_absent | all | 0/114 (0.000) | 0/6 (0.000) | 0/27 (0.000) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 1.891 | 1.727 |
| Engine seconds | 2.008 | 1.889 |
| First wave before first token | 0.166 | 0.127 |
| First-wave decoding | 0.466 | 0.459 |
| Later waves | 1.259 | 1.121 |
| Answerer calls | 1.010 | 0.840 |
| Reader waves | 2.280 | 2.000 |
| Used reader tokens | 187.000 | 158.500 |
| Unused reader tokens | 97.180 | 95.000 |
| Answerer tokens | 9.240 | 8.000 |

Equal accuracy speed ratio 0.192 (nearest measured point, outside the reference range).

Equal time em ratio 0.595.

| A1 measure | I8 | I8′ | I8″ | Change from I8 |
| --- | ---: | ---: | ---: | ---: |
| parse | 1544/1792 (0.862) | 1176/1280 (0.919) | 1807/1824 (0.991) | 0.129 |
| posted | 138/1792 (0.077) | 41/1280 (0.032) | 247/1824 (0.135) | 0.058 |
| em | 9.0/50 (0.180) | 6.0/50 (0.120) | 10.0/50 (0.200) | 0.020 [-0.120, 0.140] |

### A1/k4

Cache block requested 16, configured 528. KV group block sizes [528, 528, 528, 528]. Cached prompt tokens 63888/289013 (0.221). Reader caps reached 21.

Checks by condition. duplicate_pair 23, format 2, none 48, posted 70, sentence_not_located 192, value_equals_key 13.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 24/87 (0.276) | 10/87 (0.115) | 10/24 (0.417) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 24/87 (0.276) | 10/87 (0.115) | 10/24 (0.417) |
| first | wave1 | 14/50 (0.280) | 10/50 (0.200) | 10/14 (0.714) |
| first | wave2 | 8/31 (0.258) | 0/31 (0.000) | 0/8 (0.000) |
| first | wave3 | 2/6 (0.333) | 0/6 (0.000) | 0/2 (0.000) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 16/65 (0.246) | 7/65 (0.108) | 7/16 (0.438) |
| middle | guided | 3/10 (0.300) | 0/10 (0.000) | 0/3 (0.000) |
| middle | blind | 13/55 (0.236) | 7/55 (0.127) | 7/13 (0.538) |
| middle | wave1 | 8/33 (0.242) | 6/33 (0.182) | 6/8 (0.750) |
| middle | wave2 | 7/27 (0.259) | 1/27 (0.037) | 1/7 (0.143) |
| middle | wave3 | 1/5 (0.200) | 0/5 (0.000) | 0/1 (0.000) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 15/87 (0.172) | 6/87 (0.069) | 6/15 (0.400) |
| last | guided | 0/10 (0.000) | 0/10 (0.000) | 0/0 (—) |
| last | blind | 15/77 (0.195) | 6/77 (0.078) | 6/15 (0.400) |
| last | wave1 | 9/50 (0.180) | 5/50 (0.100) | 5/9 (0.556) |
| last | wave2 | 5/31 (0.161) | 1/31 (0.032) | 1/5 (0.200) |
| last | wave3 | 1/6 (0.167) | 0/6 (0.000) | 0/1 (0.000) |
| last | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 0/50 (0.000) | 0/0 (—) | 0/10 (0.000) |
| all | middle | 0/33 (0.000) | 0/2 (0.000) | 0/7 (0.000) |
| all | last | 4/50 (0.080) | 4/4 (1.000) | 4/6 (0.667) |
| all | earlier | 0/83 (0.000) | 0/2 (0.000) | 0/17 (0.000) |
| all | all | 4/133 (0.030) | 4/5 (0.800) | 4/23 (0.174) |
| last_present | first | 0/6 (0.000) | 0/0 (—) | 0/1 (0.000) |
| last_present | middle | 0/4 (0.000) | 0/2 (0.000) | 0/1 (0.000) |
| last_present | last | 4/6 (0.667) | 4/4 (1.000) | 4/6 (0.667) |
| last_present | earlier | 0/10 (0.000) | 0/2 (0.000) | 0/2 (0.000) |
| last_present | all | 4/16 (0.250) | 4/5 (0.800) | 4/8 (0.500) |
| last_absent | first | 0/44 (0.000) | 0/0 (—) | 0/9 (0.000) |
| last_absent | middle | 0/29 (0.000) | 0/0 (—) | 0/6 (0.000) |
| last_absent | last | 0/44 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 0/73 (0.000) | 0/0 (—) | 0/15 (0.000) |
| last_absent | all | 0/117 (0.000) | 0/0 (—) | 0/15 (0.000) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 0.837 | 0.802 |
| Engine seconds | 0.894 | 0.862 |
| First wave before first token | 0.239 | 0.221 |
| First-wave decoding | 0.254 | 0.223 |
| Later waves | 0.344 | 0.290 |
| Answerer calls | 0.280 | 0.267 |
| Reader waves | 1.740 | 2.000 |
| Used reader tokens | 50.140 | 44.500 |
| Unused reader tokens | 16.800 | 0.000 |
| Answerer tokens | 8.040 | 7.000 |

Equal accuracy speed ratio 0.414 (nearest measured point, outside the reference range).

Equal time em ratio 0.468.

| A1 measure | I8 | I8′ | I8″ | Change from I8 |
| --- | ---: | ---: | ---: | ---: |
| parse | 321/364 (0.882) | 260/284 (0.915) | 346/348 (0.994) | 0.112 |
| posted | 55/364 (0.151) | 22/284 (0.077) | 57/348 (0.164) | 0.013 |
| em | 4.0/50 (0.080) | 2.0/50 (0.040) | 7.0/50 (0.140) | 0.060 [-0.020, 0.140] |

### A3/k16

Cache block requested 16, configured 528. KV group block sizes [528, 528, 528, 528]. Cached prompt tokens 21120/468657 (0.045). Reader caps reached 49.

Checks by condition. duplicate_pair 44, duplicate_reader_value 1, format 6, none 245, posted 78, sentence_not_located 762, value_equals_key 16.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 21/72 (0.292) | 6/72 (0.083) | 6/21 (0.286) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 21/72 (0.292) | 6/72 (0.083) | 6/21 (0.286) |
| first | wave1 | 15/36 (0.417) | 6/36 (0.167) | 6/15 (0.400) |
| first | wave2 | 6/25 (0.240) | 0/25 (0.000) | 0/6 (0.000) |
| first | wave3 | 0/8 (0.000) | 0/8 (0.000) | 0/0 (—) |
| first | wave4 | 0/3 (0.000) | 0/3 (0.000) | 0/0 (—) |
| middle | all | 17/47 (0.362) | 1/47 (0.021) | 1/17 (0.059) |
| middle | guided | 0/5 (0.000) | 0/5 (0.000) | 0/0 (—) |
| middle | blind | 17/42 (0.405) | 1/42 (0.024) | 1/17 (0.059) |
| middle | wave1 | 11/22 (0.500) | 1/22 (0.045) | 1/11 (0.091) |
| middle | wave2 | 3/17 (0.176) | 0/17 (0.000) | 0/3 (0.000) |
| middle | wave3 | 3/6 (0.500) | 0/6 (0.000) | 0/3 (0.000) |
| middle | wave4 | 0/2 (0.000) | 0/2 (0.000) | 0/0 (—) |
| last | all | 12/72 (0.167) | 5/72 (0.069) | 5/12 (0.417) |
| last | guided | 12/72 (0.167) | 5/72 (0.069) | 5/12 (0.417) |
| last | blind | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave1 | 3/36 (0.083) | 2/36 (0.056) | 2/3 (0.667) |
| last | wave2 | 4/25 (0.160) | 1/25 (0.040) | 1/4 (0.250) |
| last | wave3 | 2/8 (0.250) | 2/8 (0.250) | 2/2 (1.000) |
| last | wave4 | 3/3 (1.000) | 0/3 (0.000) | 0/3 (0.000) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 0/36 (0.000) | 0/0 (—) | 0/24 (0.000) |
| all | middle | 2/22 (0.091) | 2/2 (1.000) | 2/19 (0.105) |
| all | last | 5/36 (0.139) | 5/6 (0.833) | 5/5 (1.000) |
| all | earlier | 2/58 (0.034) | 2/2 (1.000) | 2/43 (0.047) |
| all | all | 7/94 (0.074) | 7/11 (0.636) | 7/48 (0.146) |
| last_present | first | 0/5 (0.000) | 0/0 (—) | 0/2 (0.000) |
| last_present | middle | 2/3 (0.667) | 2/2 (1.000) | 2/3 (0.667) |
| last_present | last | 5/5 (1.000) | 5/6 (0.833) | 5/5 (1.000) |
| last_present | earlier | 2/8 (0.250) | 2/2 (1.000) | 2/5 (0.400) |
| last_present | all | 7/13 (0.538) | 7/11 (0.636) | 7/10 (0.700) |
| last_absent | first | 0/31 (0.000) | 0/0 (—) | 0/22 (0.000) |
| last_absent | middle | 0/19 (0.000) | 0/0 (—) | 0/16 (0.000) |
| last_absent | last | 0/31 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 0/50 (0.000) | 0/0 (—) | 0/38 (0.000) |
| last_absent | all | 0/81 (0.000) | 0/0 (—) | 0/38 (0.000) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 1.439 | 1.278 |
| Engine seconds | 1.553 | 1.494 |
| First wave before first token | 0.190 | 0.126 |
| First-wave decoding | 0.410 | 0.394 |
| Later waves | 0.839 | 0.684 |
| Answerer calls | 0.683 | 0.624 |
| Reader waves | 2.000 | 2.000 |
| Used reader tokens | 148.083 | 105.500 |
| Unused reader tokens | 73.833 | 31.000 |
| Answerer tokens | 7.556 | 7.000 |

Equal accuracy speed ratio 0.260 (nearest measured point, outside the reference range).

Equal time em ratio 0.524.

A3 key sources supporting_title 36. Skipped items 14.

| A4′ board | Tasks | EM |
| --- | ---: | ---: |
| Empty | 40 | 0.050 [0.000, 0.128] |
| Right only | 40 | 0.675 [0.525, 0.814] |
| Right plus wrong | 18 | 0.667 [0.429, 0.875] |
A4 record counts. no_unique_gold_sentence 10, no_wrong_card 22, scored 18.
A3 minus A1 last-hop posting in wave 1 -0.056 [-0.171, 0.054].
A5 saved 128 of 128 training-pool rollouts.

Predictions. Q1 pass, Q2 pass, Q3 fail.

## gemma4_12b

Stage C parse gate (A1″, K=16) 762/816 (0.934). Passed at 90%.

| Cell | Tasks | EM | F1 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1/k16 | 50 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.520 [-0.660, -0.380] | -0.691 [-0.800, -0.577] | -0.240 [-0.360, -0.120] | -0.310 [-0.435, -0.190] |
| A1/k4 | 50 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.520 [-0.660, -0.380] | -0.691 [-0.800, -0.577] | -0.220 [-0.340, -0.120] | -0.279 [-0.404, -0.166] |
| A3/k16 | 36 | 0.056 [0.000, 0.143] | 0.059 [0.000, 0.144] | -0.472 [-0.667, -0.267] | -0.619 [-0.768, -0.461] | -0.139 [-0.281, 0.000] | -0.167 [-0.309, -0.027] |

| Reference | Tasks | EM | F1 | Median seconds |
| --- | ---: | ---: | ---: | ---: |
| no_thinking | 50 | 0.620 [0.480, 0.760] | 0.718 [0.602, 0.826] | 5.232 |
| default | 50 | 0.520 [0.380, 0.660] | 0.691 [0.577, 0.800] | 5.789 |
| long_thinking | 50 | 0.560 [0.420, 0.700] | 0.726 [0.614, 0.832] | 44.367 |

| Cell | Last hop in wave 1 | Last hop by end | EM with last hop | EM without last hop | Parsed | Nonowner NONE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1/k16 | 0/50 (0.000) | 0/50 (0.000) | 0/0 (—) | 0.0/50 (0.000) | 762/816 (0.934) | 665/686 (0.969) |
| A1/k4 | 0/50 (0.000) | 0/50 (0.000) | 0/0 (—) | 0.0/50 (0.000) | 150/200 (0.750) | 73/83 (0.880) |
| A3/k16 | 0/36 (0.000) | 0/36 (0.000) | 0/0 (—) | 2.0/36 (0.056) | 530/576 (0.920) | 468/485 (0.965) |

### A1/k16

Cache block requested 16, configured 16. KV group block sizes [16, 16, 16, 16, 16, 64]. Cached prompt tokens 6272/226063 (0.028). Reader caps reached 3.

Checks by condition. format 54, none 761, posted 1.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 7/51 (0.137) | 0/51 (0.000) | 0/7 (0.000) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 7/51 (0.137) | 0/51 (0.000) | 0/7 (0.000) |
| first | wave1 | 7/50 (0.140) | 0/50 (0.000) | 0/7 (0.000) |
| first | wave2 | 0/1 (0.000) | 0/1 (0.000) | 0/0 (—) |
| first | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 8/33 (0.242) | 0/33 (0.000) | 0/8 (0.000) |
| middle | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | blind | 8/33 (0.242) | 0/33 (0.000) | 0/8 (0.000) |
| middle | wave1 | 8/33 (0.242) | 0/33 (0.000) | 0/8 (0.000) |
| middle | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 13/51 (0.255) | 0/51 (0.000) | 0/13 (0.000) |
| last | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | blind | 13/51 (0.255) | 0/51 (0.000) | 0/13 (0.000) |
| last | wave1 | 13/50 (0.260) | 0/50 (0.000) | 0/13 (0.000) |
| last | wave2 | 0/1 (0.000) | 0/1 (0.000) | 0/0 (—) |
| last | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 0/50 (0.000) | 0/0 (—) | 0/0 (—) |
| all | middle | 0/33 (0.000) | 0/0 (—) | 0/0 (—) |
| all | last | 0/50 (0.000) | 0/0 (—) | 0/0 (—) |
| all | earlier | 0/83 (0.000) | 0/0 (—) | 0/0 (—) |
| all | all | 0/133 (0.000) | 0/0 (—) | 0/0 (—) |
| last_present | first | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | middle | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | last | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | earlier | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | all | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_absent | first | 0/50 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | middle | 0/33 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | last | 0/50 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 0/83 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | all | 0/133 (0.000) | 0/0 (—) | 0/0 (—) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 0.985 | 0.945 |
| Engine seconds | 0.986 | 0.945 |
| First wave before first token | 0.110 | 0.097 |
| First-wave decoding | 0.557 | 0.521 |
| Later waves | 0.317 | 0.315 |
| Answerer calls | 0.315 | 0.314 |
| Reader waves | 1.020 | 1.000 |
| Used reader tokens | 41.700 | 38.000 |
| Unused reader tokens | 0.780 | 0.000 |
| Answerer tokens | 15.820 | 16.000 |

Equal accuracy speed ratio 6.128 (nearest measured point, outside the reference range).

Equal time em ratio 0.000 (nearest measured point, outside the reference range).

| A1 measure | I8 | I8′ | I8″ | Change from I8 |
| --- | ---: | ---: | ---: | ---: |
| parse | 788/800 (0.985) | 773/800 (0.966) | 762/816 (0.934) | -0.051 |
| posted | 0/800 (0.000) | 0/800 (0.000) | 1/816 (0.001) | 0.001 |
| em | 0.0/50 (0.000) | 0.0/50 (0.000) | 0.0/50 (0.000) | 0.000 [0.000, 0.000] |

### A1/k4

Cache block requested 16, configured 16. KV group block sizes [16, 16, 16, 16, 16, 64]. Cached prompt tokens 256/150833 (0.002). Reader caps reached 15.

Checks by condition. format 50, none 150.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 11/50 (0.220) | 0/50 (0.000) | 0/11 (0.000) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 11/50 (0.220) | 0/50 (0.000) | 0/11 (0.000) |
| first | wave1 | 11/50 (0.220) | 0/50 (0.000) | 0/11 (0.000) |
| first | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 4/33 (0.121) | 0/33 (0.000) | 0/4 (0.000) |
| middle | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | blind | 4/33 (0.121) | 0/33 (0.000) | 0/4 (0.000) |
| middle | wave1 | 4/33 (0.121) | 0/33 (0.000) | 0/4 (0.000) |
| middle | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 6/50 (0.120) | 0/50 (0.000) | 0/6 (0.000) |
| last | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | blind | 6/50 (0.120) | 0/50 (0.000) | 0/6 (0.000) |
| last | wave1 | 6/50 (0.120) | 0/50 (0.000) | 0/6 (0.000) |
| last | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 0/50 (0.000) | 0/0 (—) | 0/0 (—) |
| all | middle | 0/33 (0.000) | 0/0 (—) | 0/0 (—) |
| all | last | 0/50 (0.000) | 0/0 (—) | 0/0 (—) |
| all | earlier | 0/83 (0.000) | 0/0 (—) | 0/0 (—) |
| all | all | 0/133 (0.000) | 0/0 (—) | 0/0 (—) |
| last_present | first | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | middle | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | last | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | earlier | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | all | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_absent | first | 0/50 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | middle | 0/33 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | last | 0/50 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 0/83 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | all | 0/133 (0.000) | 0/0 (—) | 0/0 (—) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 0.949 | 0.914 |
| Engine seconds | 0.949 | 0.914 |
| First wave before first token | 0.123 | 0.102 |
| First-wave decoding | 0.514 | 0.488 |
| Later waves | 0.311 | 0.314 |
| Answerer calls | 0.310 | 0.313 |
| Reader waves | 1.000 | 1.000 |
| Used reader tokens | 25.940 | 21.000 |
| Unused reader tokens | 0.000 | 0.000 |
| Answerer tokens | 16.000 | 16.000 |

Equal accuracy speed ratio 6.337 (nearest measured point, outside the reference range).

Equal time em ratio 0.000 (nearest measured point, outside the reference range).

| A1 measure | I8 | I8′ | I8″ | Change from I8 |
| --- | ---: | ---: | ---: | ---: |
| parse | 177/200 (0.885) | 134/200 (0.670) | 150/200 (0.750) | -0.135 |
| posted | 0/200 (0.000) | 0/200 (0.000) | 0/200 (0.000) | 0.000 |
| em | 0.0/50 (0.000) | 0.0/50 (0.000) | 0.0/50 (0.000) | 0.000 [0.000, 0.000] |

### A3/k16

Cache block requested 16, configured 16. KV group block sizes [16, 16, 16, 16, 16, 64]. Cached prompt tokens 1472/185718 (0.008). Reader caps reached 10.

Checks by condition. format 46, none 530.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 5/36 (0.139) | 0/36 (0.000) | 0/5 (0.000) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 5/36 (0.139) | 0/36 (0.000) | 0/5 (0.000) |
| first | wave1 | 5/36 (0.139) | 0/36 (0.000) | 0/5 (0.000) |
| first | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 4/22 (0.182) | 0/22 (0.000) | 0/4 (0.000) |
| middle | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | blind | 4/22 (0.182) | 0/22 (0.000) | 0/4 (0.000) |
| middle | wave1 | 4/22 (0.182) | 0/22 (0.000) | 0/4 (0.000) |
| middle | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 11/36 (0.306) | 0/36 (0.000) | 0/11 (0.000) |
| last | guided | 11/36 (0.306) | 0/36 (0.000) | 0/11 (0.000) |
| last | blind | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave1 | 11/36 (0.306) | 0/36 (0.000) | 0/11 (0.000) |
| last | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 0/36 (0.000) | 0/0 (—) | 0/18 (0.000) |
| all | middle | 1/22 (0.045) | 1/1 (1.000) | 1/18 (0.056) |
| all | last | 0/36 (0.000) | 0/0 (—) | 0/0 (—) |
| all | earlier | 1/58 (0.017) | 1/1 (1.000) | 1/36 (0.028) |
| all | all | 1/94 (0.011) | 1/1 (1.000) | 1/36 (0.028) |
| last_present | first | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | middle | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | last | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | earlier | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | all | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_absent | first | 0/36 (0.000) | 0/0 (—) | 0/18 (0.000) |
| last_absent | middle | 1/22 (0.045) | 1/1 (1.000) | 1/18 (0.056) |
| last_absent | last | 0/36 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 1/58 (0.017) | 1/1 (1.000) | 1/36 (0.028) |
| last_absent | all | 1/94 (0.011) | 1/1 (1.000) | 1/36 (0.028) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 1.106 | 1.110 |
| Engine seconds | 1.106 | 1.110 |
| First wave before first token | 0.099 | 0.096 |
| First-wave decoding | 0.771 | 0.733 |
| Later waves | 0.235 | 0.313 |
| Answerer calls | 0.233 | 0.311 |
| Reader waves | 1.000 | 1.000 |
| Used reader tokens | 52.472 | 46.000 |
| Unused reader tokens | 0.000 | 0.000 |
| Answerer tokens | 11.472 | 16.000 |

Equal accuracy speed ratio 5.217 (nearest measured point, outside the reference range).

Equal time em ratio 0.090 (nearest measured point, outside the reference range).

A3 key sources supporting_title 36. Skipped items 14.

| A4′ board | Tasks | EM |
| --- | ---: | ---: |
| Empty | 40 | 0.000 [0.000, 0.000] |
| Right only | 40 | 0.500 [0.349, 0.658] |
| Right plus wrong | 37 | 0.351 [0.200, 0.513] |
A4 record counts. no_unique_gold_sentence 10, no_wrong_card 3, scored 37.
A3 minus A1 last-hop posting in wave 1 0.000 [0.000, 0.000].
A5 saved 128 of 128 training-pool rollouts.

Predictions. Q4 pass.

## gemma4_26b

A6 reference caps are 2048 tokens for no thinking and 2560 for default, whose settings come from gemma4_12b.

| Cell | Tasks | EM | F1 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A6/k16 (I8‴) | 50 | 0.140 [0.060, 0.240] | 0.184 [0.087, 0.294] | -0.460 [-0.620, -0.280] | -0.545 [-0.685, -0.399] | — | — |

| Reference | Tasks | EM | F1 | Median seconds |
| --- | ---: | ---: | ---: | ---: |
| no_thinking | 50 | 0.540 [0.400, 0.680] | 0.670 [0.548, 0.785] | 1.931 |
| default | 50 | 0.600 [0.460, 0.740] | 0.729 [0.618, 0.836] | 2.927 |

| Cell | Last hop in wave 1 | Last hop by end | EM with last hop | EM without last hop | Parsed | Nonowner NONE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A6/k16 (I8‴) | 16/50 (0.320) | 25/50 (0.500) | 7.0/25 (0.280) | 0.0/25 (0.000) | 958/963 (0.995) | 432/768 (0.562) |

### A6/k16 (I8‴)

Cache block requested 16, configured 16. KV group block sizes [16, 16, 16, 16, 16, 32]. Cached prompt tokens 88736/336047 (0.264). Reader caps reached 3.

Checks by condition. duplicate_pair 41, format 5, none 448, posted 265, sentence_not_located 153, value_equals_key 51.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 47/60 (0.783) | 35/60 (0.583) | 35/47 (0.745) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 47/60 (0.783) | 35/60 (0.583) | 35/47 (0.745) |
| first | wave1 | 37/50 (0.740) | 34/50 (0.680) | 34/37 (0.919) |
| first | wave2 | 10/10 (1.000) | 1/10 (0.100) | 1/10 (0.100) |
| first | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 31/59 (0.525) | 20/59 (0.339) | 20/31 (0.645) |
| middle | guided | 7/20 (0.350) | 1/20 (0.050) | 1/7 (0.143) |
| middle | blind | 24/39 (0.615) | 19/39 (0.487) | 19/24 (0.792) |
| middle | wave1 | 20/33 (0.606) | 19/33 (0.576) | 19/20 (0.950) |
| middle | wave2 | 10/24 (0.417) | 1/24 (0.042) | 1/10 (0.100) |
| middle | wave3 | 1/2 (0.500) | 0/2 (0.000) | 0/1 (0.000) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 34/86 (0.395) | 26/86 (0.302) | 26/34 (0.765) |
| last | guided | 13/23 (0.565) | 6/23 (0.261) | 6/13 (0.462) |
| last | blind | 21/63 (0.333) | 20/63 (0.317) | 20/21 (0.952) |
| last | wave1 | 17/50 (0.340) | 16/50 (0.320) | 16/17 (0.941) |
| last | wave2 | 17/35 (0.486) | 10/35 (0.286) | 10/17 (0.588) |
| last | wave3 | 0/1 (0.000) | 0/1 (0.000) | 0/0 (—) |
| last | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 6/50 (0.120) | 6/7 (0.857) | 6/35 (0.171) |
| all | middle | 2/33 (0.061) | 2/2 (1.000) | 2/20 (0.100) |
| all | last | 16/50 (0.320) | 16/16 (1.000) | 16/26 (0.615) |
| all | earlier | 8/83 (0.096) | 8/9 (0.889) | 8/55 (0.145) |
| all | all | 24/133 (0.180) | 24/28 (0.857) | 24/81 (0.296) |
| last_present | first | 6/25 (0.240) | 6/7 (0.857) | 6/20 (0.300) |
| last_present | middle | 2/15 (0.133) | 2/2 (1.000) | 2/10 (0.200) |
| last_present | last | 16/25 (0.640) | 16/16 (1.000) | 16/26 (0.615) |
| last_present | earlier | 8/40 (0.200) | 8/9 (0.889) | 8/30 (0.267) |
| last_present | all | 24/65 (0.369) | 24/26 (0.923) | 24/56 (0.429) |
| last_absent | first | 0/25 (0.000) | 0/0 (—) | 0/15 (0.000) |
| last_absent | middle | 0/18 (0.000) | 0/0 (—) | 0/10 (0.000) |
| last_absent | last | 0/25 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 0/43 (0.000) | 0/0 (—) | 0/25 (0.000) |
| last_absent | all | 0/68 (0.000) | 0/2 (0.000) | 0/25 (0.000) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 0.770 | 0.676 |
| Engine seconds | 0.771 | 0.677 |
| First wave before first token | 0.145 | 0.102 |
| First-wave decoding | 0.245 | 0.230 |
| Later waves | 0.380 | 0.296 |
| Answerer calls | 0.190 | 0.142 |
| Reader waves | 1.880 | 2.000 |
| Used reader tokens | 86.000 | 76.000 |
| Unused reader tokens | 0.000 | 0.000 |
| Answerer tokens | 13.100 | 16.000 |

Equal accuracy speed ratio 2.855 (nearest measured point, outside the reference range).

Equal time em ratio 0.259 (nearest measured point, outside the reference range).
## qwen38

A6 reference caps are 512 tokens for no thinking and 1024 for default, whose settings come from qwen35_9b.

| Cell | Tasks | EM | F1 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A6/k16 (I8‴) | 50 | 0.380 [0.260, 0.520] | 0.443 [0.316, 0.575] | -0.140 [-0.320, 0.040] | -0.113 [-0.278, 0.056] | — | — |

| Reference | Tasks | EM | F1 | Median seconds |
| --- | ---: | ---: | ---: | ---: |
| no_thinking | 50 | 0.440 [0.300, 0.580] | 0.484 [0.353, 0.619] | 11.573 |
| default | 50 | 0.520 [0.380, 0.660] | 0.556 [0.423, 0.691] | 22.622 |

| Cell | Last hop in wave 1 | Last hop by end | EM with last hop | EM without last hop | Parsed | Nonowner NONE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A6/k16 (I8‴) | 16/50 (0.320) | 19/50 (0.380) | 16.0/19 (0.842) | 3.0/31 (0.097) | 943/1097 (0.860) | 109/885 (0.123) |

### A6/k16 (I8‴)

Cache block requested 16, configured 784. KV group block sizes [784, 784, 784, 784]. Cached prompt tokens 61936/527530 (0.117). Reader caps reached 136.

Checks by condition. duplicate_pair 62, format 154, none 112, posted 473, sentence_not_located 170, value_equals_key 126.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 50/71 (0.704) | 33/71 (0.465) | 33/50 (0.660) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 50/71 (0.704) | 33/71 (0.465) | 33/50 (0.660) |
| first | wave1 | 38/50 (0.760) | 33/50 (0.660) | 33/38 (0.868) |
| first | wave2 | 11/19 (0.579) | 0/19 (0.000) | 0/11 (0.000) |
| first | wave3 | 1/2 (0.500) | 0/2 (0.000) | 0/1 (0.000) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 29/61 (0.475) | 21/61 (0.344) | 21/29 (0.724) |
| middle | guided | 9/18 (0.500) | 4/18 (0.222) | 4/9 (0.444) |
| middle | blind | 20/43 (0.465) | 17/43 (0.395) | 17/20 (0.850) |
| middle | wave1 | 19/33 (0.576) | 17/33 (0.515) | 17/19 (0.895) |
| middle | wave2 | 8/24 (0.333) | 4/24 (0.167) | 4/8 (0.500) |
| middle | wave3 | 2/4 (0.500) | 0/4 (0.000) | 0/2 (0.000) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 27/91 (0.297) | 19/91 (0.209) | 19/27 (0.704) |
| last | guided | 5/27 (0.185) | 3/27 (0.111) | 3/5 (0.600) |
| last | blind | 22/64 (0.344) | 16/64 (0.250) | 16/22 (0.727) |
| last | wave1 | 17/50 (0.340) | 16/50 (0.320) | 16/17 (0.941) |
| last | wave2 | 9/38 (0.237) | 3/38 (0.079) | 3/9 (0.333) |
| last | wave3 | 1/2 (0.500) | 0/2 (0.000) | 0/1 (0.000) |
| last | wave4 | 0/1 (0.000) | 0/1 (0.000) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 7/50 (0.140) | 7/7 (1.000) | 7/33 (0.212) |
| all | middle | 2/33 (0.061) | 2/2 (1.000) | 2/21 (0.095) |
| all | last | 17/50 (0.340) | 17/17 (1.000) | 17/19 (0.895) |
| all | earlier | 9/83 (0.108) | 9/9 (1.000) | 9/54 (0.167) |
| all | all | 26/133 (0.195) | 26/45 (0.578) | 26/73 (0.356) |
| last_present | first | 7/19 (0.368) | 7/7 (1.000) | 7/13 (0.538) |
| last_present | middle | 2/8 (0.250) | 2/2 (1.000) | 2/6 (0.333) |
| last_present | last | 17/19 (0.895) | 17/17 (1.000) | 17/19 (0.895) |
| last_present | earlier | 9/27 (0.333) | 9/9 (1.000) | 9/19 (0.474) |
| last_present | all | 26/46 (0.565) | 26/44 (0.591) | 26/38 (0.684) |
| last_absent | first | 0/31 (0.000) | 0/0 (—) | 0/20 (0.000) |
| last_absent | middle | 0/25 (0.000) | 0/0 (—) | 0/15 (0.000) |
| last_absent | last | 0/31 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 0/56 (0.000) | 0/0 (—) | 0/35 (0.000) |
| last_absent | all | 0/87 (0.000) | 0/1 (0.000) | 0/35 (0.000) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 4.583 | 4.439 |
| Engine seconds | 4.583 | 4.440 |
| First wave before first token | 0.972 | 1.025 |
| First-wave decoding | 0.987 | 1.118 |
| Later waves | 2.623 | 2.464 |
| Answerer calls | 0.513 | 0.457 |
| Reader waves | 2.080 | 2.000 |
| Used reader tokens | 200.760 | 189.000 |
| Unused reader tokens | 0.000 | 0.000 |
| Answerer tokens | 9.940 | 8.000 |

Equal accuracy speed ratio 2.607 (nearest measured point, outside the reference range).

Equal time em ratio 0.864 (nearest measured point, outside the reference range).
## gemma4_31b

A6 reference caps are 2048 tokens for no thinking and 2560 for default, whose settings come from gemma4_12b.

| Cell | Tasks | EM | F1 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A6/k16 (I8‴) | 50 | 0.020 [0.000, 0.060] | 0.030 [0.000, 0.080] | -0.520 [-0.660, -0.360] | -0.631 [-0.763, -0.488] | — | — |

| Reference | Tasks | EM | F1 | Median seconds |
| --- | ---: | ---: | ---: | ---: |
| no_thinking | 50 | 0.520 [0.380, 0.660] | 0.665 [0.546, 0.777] | 7.688 |
| default | 50 | 0.540 [0.400, 0.680] | 0.661 [0.541, 0.778] | 8.380 |

| Cell | Last hop in wave 1 | Last hop by end | EM with last hop | EM without last hop | Parsed | Nonowner NONE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A6/k16 (I8‴) | 0/50 (0.000) | 0/50 (0.000) | 0/0 (—) | 1.0/50 (0.020) | 659/800 (0.824) | 623/672 (0.927) |

### A6/k16 (I8‴)

Cache block requested 16, configured 16. KV group block sizes [16, 16, 16, 16, 16, 32]. Cached prompt tokens 28032/219497 (0.128). Reader caps reached 0.

Checks by condition. format 141, none 659.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 34/50 (0.680) | 0/50 (0.000) | 0/34 (0.000) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 34/50 (0.680) | 0/50 (0.000) | 0/34 (0.000) |
| first | wave1 | 34/50 (0.680) | 0/50 (0.000) | 0/34 (0.000) |
| first | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 15/33 (0.455) | 0/33 (0.000) | 0/15 (0.000) |
| middle | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | blind | 15/33 (0.455) | 0/33 (0.000) | 0/15 (0.000) |
| middle | wave1 | 15/33 (0.455) | 0/33 (0.000) | 0/15 (0.000) |
| middle | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 15/50 (0.300) | 0/50 (0.000) | 0/15 (0.000) |
| last | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | blind | 15/50 (0.300) | 0/50 (0.000) | 0/15 (0.000) |
| last | wave1 | 15/50 (0.300) | 0/50 (0.000) | 0/15 (0.000) |
| last | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 0/50 (0.000) | 0/0 (—) | 0/0 (—) |
| all | middle | 0/33 (0.000) | 0/0 (—) | 0/0 (—) |
| all | last | 0/50 (0.000) | 0/0 (—) | 0/0 (—) |
| all | earlier | 0/83 (0.000) | 0/0 (—) | 0/0 (—) |
| all | all | 0/133 (0.000) | 0/0 (—) | 0/0 (—) |
| last_present | first | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | middle | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | last | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | earlier | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | all | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_absent | first | 0/50 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | middle | 0/33 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | last | 0/50 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 0/83 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | all | 0/133 (0.000) | 0/0 (—) | 0/0 (—) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 2.287 | 2.236 |
| Engine seconds | 2.288 | 2.237 |
| First wave before first token | 0.337 | 0.163 |
| First-wave decoding | 1.264 | 1.366 |
| Later waves | 0.685 | 0.709 |
| Answerer calls | 0.683 | 0.707 |
| Reader waves | 1.000 | 1.000 |
| Used reader tokens | 52.320 | 47.500 |
| Unused reader tokens | 0.000 | 0.000 |
| Answerer tokens | 14.740 | 16.000 |

Equal accuracy speed ratio 3.438 (nearest measured point, outside the reference range).

Equal time em ratio 0.038 (nearest measured point, outside the reference range).
## A4′ answerer effects

| Answerer | Donor rule | Right/wrong pairs | No donor | Δ⁺ | Δ⁻ | c* |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| qwen35_9b | Same-base A1′ K=16 | 18 | 22 | 0.625 [0.472, 0.769] | 0.000 [-0.222, 0.222] | 0.000 |
| gemma4_12b | Qwen A1″ K=16, first non-gold VALUE | 37 | 3 | 0.500 [0.349, 0.658] | 0.162 [0.000, 0.324] | 0.245 |

## GPU lock time

| Job | Seconds |
| --- | ---: |
| logs/smoke_v4pp_A1_gemma4_12b.log | 160 |
| logs/smoke_v4pp_A1_qwen35_9b.log | 204 |
| logs/smoke_v4pp_A3_gemma4_12b.log | 107 |
| logs/smoke_v4pp_A3_qwen35_9b.log | 126 |
| logs/smoke_v4pp_A4_cross_base_gemma4_12b.log | 74 |
| logs/smoke_v4pp_A4_gemma4_12b.log | 92 |
| logs/smoke_v4pp_A4_qwen35_9b.log | 96 |
| logs/smoke_v4pp_A5_gemma4_12b.log | 214 |
| logs/smoke_v4pp_A5_qwen35_9b.log | 319 |
| logs/smoke_v4pp_A6_gemma4_26b.log | 508 |
| logs/smoke_v4pp_A6_gemma4_31b.log | 159 |
| logs/smoke_v4pp_A6_gemma4_31b_retry.log | 1150 |
| logs/smoke_v4pp_A6_qwen38.log | 636 |
