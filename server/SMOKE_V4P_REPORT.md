# I8′ keyed-relay smoke

A5 uses training-pool positions 1025–1152 in registered order. A4′ adds the first A1′ card whose value contains no gold hop alias.

Accuracy differences subtract the named reference. Intervals resample problems 10,000 times. Answerer timing overlaps reader timing when they share a batch.

## qwen35_9b

Stage C parse gate (A1′, K=16) 1176/1280 (0.919). Passed at 90%.

| Cell | Tasks | EM | F1 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1/k16 | 50 | 0.120 [0.040, 0.220] | 0.156 [0.070, 0.256] | -0.340 [-0.500, -0.180] | -0.339 [-0.494, -0.180] | -0.100 [-0.240, 0.040] | -0.135 [-0.274, 0.003] |
| A1/k4 | 50 | 0.040 [0.000, 0.100] | 0.118 [0.049, 0.196] | -0.420 [-0.560, -0.280] | -0.377 [-0.520, -0.234] | 0.040 [0.000, 0.100] | 0.035 [-0.049, 0.123] |
| A3/k16 | 48 | 0.188 [0.083, 0.306] | 0.206 [0.102, 0.324] | -0.250 [-0.408, -0.087] | -0.267 [-0.417, -0.115] | -0.021 [-0.167, 0.125] | -0.062 [-0.203, 0.078] |

| Reference | Tasks | EM | F1 | Median seconds |
| --- | ---: | ---: | ---: | ---: |
| no_thinking | 50 | 0.280 [0.160, 0.400] | 0.379 [0.259, 0.504] | 0.332 |
| default | 50 | 0.460 [0.320, 0.600] | 0.495 [0.363, 0.628] | 4.821 |
| long_thinking | 50 | 0.480 [0.340, 0.620] | 0.588 [0.463, 0.711] | 62.612 |

| Cell | Last hop in wave 1 | Last hop by end | EM with last hop | EM without last hop | Parsed | Nonowner NONE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1/k16 | 2/50 (0.040) | 4/50 (0.080) | 3.0/4 (0.750) | 3.0/46 (0.065) | 1176/1280 (0.919) | 463/1073 (0.432) |
| A1/k4 | 1/50 (0.020) | 1/50 (0.020) | 0.0/1 (0.000) | 2.0/49 (0.041) | 260/284 (0.915) | 44/122 (0.361) |
| A3/k16 | 3/48 (0.062) | 6/48 (0.125) | 4.0/6 (0.667) | 5.0/42 (0.119) | 1098/1232 (0.891) | 360/1028 (0.350) |

### A1/k16

Cache block requested 16, configured 528. KV group block sizes [528, 528, 528, 528]. Cached prompt tokens 7920/442264 (0.018). Reader caps reached 29.

Checks by condition. duplicate_pair 9, format 104, none 502, posted 43, sentence_not_located 540, value_equals_key 82.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 35/80 (0.438) | 7/80 (0.087) | 7/35 (0.200) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 35/80 (0.438) | 7/80 (0.087) | 7/35 (0.200) |
| first | wave1 | 22/50 (0.440) | 7/50 (0.140) | 7/22 (0.318) |
| first | wave2 | 11/25 (0.440) | 0/25 (0.000) | 0/11 (0.000) |
| first | wave3 | 2/5 (0.400) | 0/5 (0.000) | 0/2 (0.000) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 9/57 (0.158) | 1/57 (0.018) | 1/9 (0.111) |
| middle | guided | 0/3 (0.000) | 0/3 (0.000) | 0/0 (—) |
| middle | blind | 9/54 (0.167) | 1/54 (0.019) | 1/9 (0.111) |
| middle | wave1 | 7/33 (0.212) | 1/33 (0.030) | 1/7 (0.143) |
| middle | wave2 | 2/21 (0.095) | 0/21 (0.000) | 0/2 (0.000) |
| middle | wave3 | 0/3 (0.000) | 0/3 (0.000) | 0/0 (—) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 10/80 (0.125) | 4/80 (0.050) | 4/10 (0.400) |
| last | guided | 1/7 (0.143) | 1/7 (0.143) | 1/1 (1.000) |
| last | blind | 9/73 (0.123) | 3/73 (0.041) | 3/9 (0.333) |
| last | wave1 | 7/50 (0.140) | 2/50 (0.040) | 2/7 (0.286) |
| last | wave2 | 3/25 (0.120) | 2/25 (0.080) | 2/3 (0.667) |
| last | wave3 | 0/5 (0.000) | 0/5 (0.000) | 0/0 (—) |
| last | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 1/50 (0.020) | 1/1 (1.000) | 1/7 (0.143) |
| all | middle | 0/33 (0.000) | 0/1 (0.000) | 0/1 (0.000) |
| all | last | 4/50 (0.080) | 4/4 (1.000) | 4/4 (1.000) |
| all | earlier | 1/83 (0.012) | 1/2 (0.500) | 1/8 (0.125) |
| all | all | 5/133 (0.038) | 5/5 (1.000) | 5/12 (0.417) |
| last_present | first | 1/4 (0.250) | 1/1 (1.000) | 1/1 (1.000) |
| last_present | middle | 0/2 (0.000) | 0/1 (0.000) | 0/0 (—) |
| last_present | last | 4/4 (1.000) | 4/4 (1.000) | 4/4 (1.000) |
| last_present | earlier | 1/6 (0.167) | 1/2 (0.500) | 1/1 (1.000) |
| last_present | all | 5/10 (0.500) | 5/5 (1.000) | 5/5 (1.000) |
| last_absent | first | 0/46 (0.000) | 0/0 (—) | 0/6 (0.000) |
| last_absent | middle | 0/31 (0.000) | 0/0 (—) | 0/1 (0.000) |
| last_absent | last | 0/46 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 0/77 (0.000) | 0/0 (—) | 0/7 (0.000) |
| last_absent | all | 0/123 (0.000) | 0/0 (—) | 0/7 (0.000) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 1.211 | 1.005 |
| Engine seconds | 1.253 | 1.032 |
| First wave before first token | 0.154 | 0.113 |
| First-wave decoding | 0.501 | 0.541 |
| Later waves | 0.555 | 0.333 |
| Answerer calls | 0.425 | 0.314 |
| Reader waves | 1.600 | 1.500 |
| Used reader tokens | 208.420 | 165.500 |
| Unused reader tokens | 33.440 | 0.000 |
| Answerer tokens | 7.480 | 7.000 |

Equal accuracy speed ratio 0.330 (nearest measured point, outside the reference range).

Equal time em ratio 0.391.

| A1 measure | I8 | I8′ | Change |
| --- | ---: | ---: | ---: |
| parse | 1544/1792 (0.862) | 1176/1280 (0.919) | 0.057 |
| posted | 138/1792 (0.077) | 41/1280 (0.032) | -0.045 |
| em | 9.0/50 (0.180) | 6.0/50 (0.120) | -0.060 [-0.160, 0.020] |

### A1/k4

Cache block requested 16, configured 528. KV group block sizes [528, 528, 528, 528]. Cached prompt tokens 36960/230585 (0.160). Reader caps reached 0.

Checks by condition. duplicate_pair 7, format 24, none 75, posted 23, sentence_not_located 133, value_equals_key 22.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 27/71 (0.380) | 10/71 (0.141) | 10/27 (0.370) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 27/71 (0.380) | 10/71 (0.141) | 10/27 (0.370) |
| first | wave1 | 20/50 (0.400) | 10/50 (0.200) | 10/20 (0.500) |
| first | wave2 | 7/19 (0.368) | 0/19 (0.000) | 0/7 (0.000) |
| first | wave3 | 0/2 (0.000) | 0/2 (0.000) | 0/0 (—) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 9/41 (0.220) | 1/41 (0.024) | 1/9 (0.111) |
| middle | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | blind | 9/41 (0.220) | 1/41 (0.024) | 1/9 (0.111) |
| middle | wave1 | 6/33 (0.182) | 1/33 (0.030) | 1/6 (0.167) |
| middle | wave2 | 3/6 (0.500) | 0/6 (0.000) | 0/3 (0.000) |
| middle | wave3 | 0/2 (0.000) | 0/2 (0.000) | 0/0 (—) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 5/71 (0.070) | 1/71 (0.014) | 1/5 (0.200) |
| last | guided | 1/11 (0.091) | 0/11 (0.000) | 0/1 (0.000) |
| last | blind | 4/60 (0.067) | 1/60 (0.017) | 1/4 (0.250) |
| last | wave1 | 2/50 (0.040) | 1/50 (0.020) | 1/2 (0.500) |
| last | wave2 | 2/19 (0.105) | 0/19 (0.000) | 0/2 (0.000) |
| last | wave3 | 1/2 (0.500) | 0/2 (0.000) | 0/1 (0.000) |
| last | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 0/50 (0.000) | 0/0 (—) | 0/10 (0.000) |
| all | middle | 0/33 (0.000) | 0/0 (—) | 0/1 (0.000) |
| all | last | 1/50 (0.020) | 1/1 (1.000) | 1/1 (1.000) |
| all | earlier | 0/83 (0.000) | 0/0 (—) | 0/11 (0.000) |
| all | all | 1/133 (0.008) | 1/1 (1.000) | 1/12 (0.083) |
| last_present | first | 0/1 (0.000) | 0/0 (—) | 0/0 (—) |
| last_present | middle | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | last | 1/1 (1.000) | 1/1 (1.000) | 1/1 (1.000) |
| last_present | earlier | 0/1 (0.000) | 0/0 (—) | 0/0 (—) |
| last_present | all | 1/2 (0.500) | 1/1 (1.000) | 1/1 (1.000) |
| last_absent | first | 0/49 (0.000) | 0/0 (—) | 0/10 (0.000) |
| last_absent | middle | 0/33 (0.000) | 0/0 (—) | 0/1 (0.000) |
| last_absent | last | 0/49 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 0/82 (0.000) | 0/0 (—) | 0/11 (0.000) |
| last_absent | all | 0/131 (0.000) | 0/0 (—) | 0/11 (0.000) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 0.686 | 0.638 |
| Engine seconds | 0.710 | 0.656 |
| First wave before first token | 0.215 | 0.212 |
| First-wave decoding | 0.241 | 0.219 |
| Later waves | 0.229 | 0.142 |
| Answerer calls | 0.190 | 0.140 |
| Reader waves | 1.420 | 1.000 |
| Used reader tokens | 48.520 | 44.000 |
| Unused reader tokens | 8.800 | 0.000 |
| Answerer tokens | 7.420 | 7.000 |

Equal accuracy speed ratio 0.520 (nearest measured point, outside the reference range).

Equal time em ratio 0.137.

| A1 measure | I8 | I8′ | Change |
| --- | ---: | ---: | ---: |
| parse | 321/364 (0.882) | 260/284 (0.915) | 0.034 |
| posted | 55/364 (0.151) | 22/284 (0.077) | -0.074 |
| em | 4.0/50 (0.080) | 2.0/50 (0.040) | -0.040 [-0.100, 0.000] |

### A3/k16

Cache block requested 16, configured 528. KV group block sizes [528, 528, 528, 528]. Cached prompt tokens 24816/504192 (0.049). Reader caps reached 44.

Checks by condition. duplicate_pair 10, duplicate_reader_value 2, format 134, none 407, posted 44, sentence_not_located 540, value_equals_key 95.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 26/77 (0.338) | 4/77 (0.052) | 4/26 (0.154) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 26/77 (0.338) | 4/77 (0.052) | 4/26 (0.154) |
| first | wave1 | 18/48 (0.375) | 3/48 (0.062) | 3/18 (0.167) |
| first | wave2 | 3/17 (0.176) | 1/17 (0.059) | 1/3 (0.333) |
| first | wave3 | 3/9 (0.333) | 0/9 (0.000) | 0/3 (0.000) |
| first | wave4 | 2/3 (0.667) | 0/3 (0.000) | 0/2 (0.000) |
| middle | all | 12/57 (0.211) | 0/57 (0.000) | 0/12 (0.000) |
| middle | guided | 1/3 (0.333) | 0/3 (0.000) | 0/1 (0.000) |
| middle | blind | 11/54 (0.204) | 0/54 (0.000) | 0/11 (0.000) |
| middle | wave1 | 6/33 (0.182) | 0/33 (0.000) | 0/6 (0.000) |
| middle | wave2 | 2/12 (0.167) | 0/12 (0.000) | 0/2 (0.000) |
| middle | wave3 | 2/8 (0.250) | 0/8 (0.000) | 0/2 (0.000) |
| middle | wave4 | 2/4 (0.500) | 0/4 (0.000) | 0/2 (0.000) |
| last | all | 13/77 (0.169) | 6/77 (0.078) | 6/13 (0.462) |
| last | guided | 13/77 (0.169) | 6/77 (0.078) | 6/13 (0.462) |
| last | blind | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave1 | 6/48 (0.125) | 3/48 (0.062) | 3/6 (0.500) |
| last | wave2 | 6/17 (0.353) | 3/17 (0.176) | 3/6 (0.500) |
| last | wave3 | 1/9 (0.111) | 0/9 (0.000) | 0/1 (0.000) |
| last | wave4 | 0/3 (0.000) | 0/3 (0.000) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 5/48 (0.104) | 5/5 (1.000) | 5/27 (0.185) |
| all | middle | 1/33 (0.030) | 1/1 (1.000) | 1/25 (0.040) |
| all | last | 5/48 (0.104) | 5/5 (1.000) | 5/6 (0.833) |
| all | earlier | 6/81 (0.074) | 6/6 (1.000) | 6/52 (0.115) |
| all | all | 11/129 (0.085) | 11/12 (0.917) | 11/58 (0.190) |
| last_present | first | 4/6 (0.667) | 4/4 (1.000) | 4/8 (0.500) |
| last_present | middle | 0/1 (0.000) | 0/0 (—) | 0/1 (0.000) |
| last_present | last | 5/6 (0.833) | 5/5 (1.000) | 5/6 (0.833) |
| last_present | earlier | 4/7 (0.571) | 4/4 (1.000) | 4/9 (0.444) |
| last_present | all | 9/13 (0.692) | 9/9 (1.000) | 9/15 (0.600) |
| last_absent | first | 1/42 (0.024) | 1/1 (1.000) | 1/19 (0.053) |
| last_absent | middle | 1/32 (0.031) | 1/1 (1.000) | 1/24 (0.042) |
| last_absent | last | 0/42 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 2/74 (0.027) | 2/2 (1.000) | 2/43 (0.047) |
| last_absent | all | 2/116 (0.017) | 2/3 (0.667) | 2/43 (0.047) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 1.365 | 0.967 |
| Engine seconds | 1.426 | 0.967 |
| First wave before first token | 0.211 | 0.126 |
| First-wave decoding | 0.540 | 0.582 |
| Later waves | 0.613 | 0.144 |
| Answerer calls | 0.472 | 0.139 |
| Reader waves | 1.604 | 1.000 |
| Used reader tokens | 212.667 | 182.500 |
| Unused reader tokens | 48.708 | 0.000 |
| Answerer tokens | 7.938 | 7.000 |

Equal accuracy speed ratio 0.343 (nearest measured point, outside the reference range).

Equal time em ratio 0.614.

A3 key sources question_reference 13, subject 21, supporting_title 14. Skipped items 2.

| A4′ board | Tasks | EM |
| --- | ---: | ---: |
| Empty | 0 | — |
| Right only | 0 | — |
| Right plus wrong | 0 | — |

Paired Δ⁺ —. Paired Δ⁻ —. c* —.
A4 record counts. Pending.
A3 minus A1 last-hop posting in wave 1 0.021 [-0.064, 0.120].
A5 saved 0 of 128 training-pool rollouts.

Predictions. P1 pass, P2 fail, P3 fail.

## gemma4_12b

Stage C parse gate (A1′, K=16) 773/800 (0.966). Passed at 90%.

| Cell | Tasks | EM | F1 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1/k16 | 50 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.520 [-0.660, -0.380] | -0.691 [-0.800, -0.577] | -0.240 [-0.360, -0.120] | -0.310 [-0.435, -0.190] |
| A1/k4 | 50 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.520 [-0.660, -0.380] | -0.691 [-0.800, -0.577] | -0.220 [-0.340, -0.120] | -0.279 [-0.404, -0.166] |
| A3/k16 | 48 | 0.042 [0.000, 0.104] | 0.054 [0.002, 0.122] | -0.500 [-0.660, -0.333] | -0.635 [-0.759, -0.506] | -0.208 [-0.340, -0.083] | -0.238 [-0.365, -0.108] |

| Reference | Tasks | EM | F1 | Median seconds |
| --- | ---: | ---: | ---: | ---: |
| no_thinking | 50 | 0.620 [0.480, 0.760] | 0.718 [0.602, 0.826] | 5.232 |
| default | 50 | 0.520 [0.380, 0.660] | 0.691 [0.577, 0.800] | 5.789 |
| long_thinking | 50 | 0.560 [0.420, 0.700] | 0.726 [0.614, 0.832] | 44.367 |

| Cell | Last hop in wave 1 | Last hop by end | EM with last hop | EM without last hop | Parsed | Nonowner NONE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1/k16 | 0/50 (0.000) | 0/50 (0.000) | 0/0 (—) | 0.0/50 (0.000) | 773/800 (0.966) | 660/672 (0.982) |
| A1/k4 | 0/50 (0.000) | 0/50 (0.000) | 0/0 (—) | 0.0/50 (0.000) | 134/200 (0.670) | 71/83 (0.855) |
| A3/k16 | 0/48 (0.000) | 0/48 (0.000) | 0/0 (—) | 2.0/48 (0.042) | 690/768 (0.898) | 608/644 (0.944) |

### A1/k16

Cache block requested 16, configured 16. KV group block sizes [16, 16, 16, 16, 16, 64]. Cached prompt tokens 1856/236297 (0.008). Reader caps reached 4.

Checks by condition. format 27, none 773.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 3/50 (0.060) | 0/50 (0.000) | 0/3 (0.000) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 3/50 (0.060) | 0/50 (0.000) | 0/3 (0.000) |
| first | wave1 | 3/50 (0.060) | 0/50 (0.000) | 0/3 (0.000) |
| first | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 1/33 (0.030) | 0/33 (0.000) | 0/1 (0.000) |
| middle | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | blind | 1/33 (0.030) | 0/33 (0.000) | 0/1 (0.000) |
| middle | wave1 | 1/33 (0.030) | 0/33 (0.000) | 0/1 (0.000) |
| middle | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 3/50 (0.060) | 0/50 (0.000) | 0/3 (0.000) |
| last | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | blind | 3/50 (0.060) | 0/50 (0.000) | 0/3 (0.000) |
| last | wave1 | 3/50 (0.060) | 0/50 (0.000) | 0/3 (0.000) |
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
| Task seconds | 1.020 | 0.963 |
| Engine seconds | 1.021 | 0.964 |
| First wave before first token | 0.095 | 0.094 |
| First-wave decoding | 0.610 | 0.541 |
| Later waves | 0.314 | 0.313 |
| Answerer calls | 0.312 | 0.312 |
| Reader waves | 1.000 | 1.000 |
| Used reader tokens | 41.160 | 32.000 |
| Unused reader tokens | 0.000 | 0.000 |
| Answerer tokens | 15.980 | 16.000 |

Equal accuracy speed ratio 6.009 (nearest measured point, outside the reference range).

Equal time em ratio 0.000 (nearest measured point, outside the reference range).

| A1 measure | I8 | I8′ | Change |
| --- | ---: | ---: | ---: |
| parse | 788/800 (0.985) | 773/800 (0.966) | -0.019 |
| posted | 0/800 (0.000) | 0/800 (0.000) | 0.000 |
| em | 0.0/50 (0.000) | 0.0/50 (0.000) | 0.000 [0.000, 0.000] |

### A1/k4

Cache block requested 16, configured 16. KV group block sizes [16, 16, 16, 16, 16, 64]. Cached prompt tokens 256/155033 (0.002). Reader caps reached 18.

Checks by condition. format 66, none 134.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 12/50 (0.240) | 0/50 (0.000) | 0/12 (0.000) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 12/50 (0.240) | 0/50 (0.000) | 0/12 (0.000) |
| first | wave1 | 12/50 (0.240) | 0/50 (0.000) | 0/12 (0.000) |
| first | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 7/33 (0.212) | 0/33 (0.000) | 0/7 (0.000) |
| middle | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | blind | 7/33 (0.212) | 0/33 (0.000) | 0/7 (0.000) |
| middle | wave1 | 7/33 (0.212) | 0/33 (0.000) | 0/7 (0.000) |
| middle | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 2/50 (0.040) | 0/50 (0.000) | 0/2 (0.000) |
| last | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | blind | 2/50 (0.040) | 0/50 (0.000) | 0/2 (0.000) |
| last | wave1 | 2/50 (0.040) | 0/50 (0.000) | 0/2 (0.000) |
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
| Task seconds | 1.032 | 1.051 |
| Engine seconds | 1.032 | 1.051 |
| First wave before first token | 0.135 | 0.113 |
| First-wave decoding | 0.585 | 0.573 |
| Later waves | 0.311 | 0.313 |
| Answerer calls | 0.309 | 0.312 |
| Reader waves | 1.000 | 1.000 |
| Used reader tokens | 34.300 | 27.000 |
| Unused reader tokens | 0.000 | 0.000 |
| Answerer tokens | 16.000 | 16.000 |

Equal accuracy speed ratio 5.510 (nearest measured point, outside the reference range).

Equal time em ratio 0.000 (nearest measured point, outside the reference range).

| A1 measure | I8 | I8′ | Change |
| --- | ---: | ---: | ---: |
| parse | 177/200 (0.885) | 134/200 (0.670) | -0.215 |
| posted | 0/200 (0.000) | 0/200 (0.000) | 0.000 |
| em | 0.0/50 (0.000) | 0.0/50 (0.000) | 0.000 [0.000, 0.000] |

### A3/k16

Cache block requested 16, configured 16. KV group block sizes [16, 16, 16, 16, 16, 64]. Cached prompt tokens 1664/265878 (0.006). Reader caps reached 15.

Checks by condition. format 78, none 690.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 9/48 (0.188) | 0/48 (0.000) | 0/9 (0.000) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 9/48 (0.188) | 0/48 (0.000) | 0/9 (0.000) |
| first | wave1 | 9/48 (0.188) | 0/48 (0.000) | 0/9 (0.000) |
| first | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 3/33 (0.091) | 0/33 (0.000) | 0/3 (0.000) |
| middle | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | blind | 3/33 (0.091) | 0/33 (0.000) | 0/3 (0.000) |
| middle | wave1 | 3/33 (0.091) | 0/33 (0.000) | 0/3 (0.000) |
| middle | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 16/48 (0.333) | 0/48 (0.000) | 0/16 (0.000) |
| last | guided | 16/48 (0.333) | 0/48 (0.000) | 0/16 (0.000) |
| last | blind | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave1 | 16/48 (0.333) | 0/48 (0.000) | 0/16 (0.000) |
| last | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 0/48 (0.000) | 0/0 (—) | 0/23 (0.000) |
| all | middle | 1/33 (0.030) | 1/1 (1.000) | 1/25 (0.040) |
| all | last | 0/48 (0.000) | 0/0 (—) | 0/0 (—) |
| all | earlier | 1/81 (0.012) | 1/1 (1.000) | 1/48 (0.021) |
| all | all | 1/129 (0.008) | 1/1 (1.000) | 1/48 (0.021) |
| last_present | first | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | middle | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | last | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | earlier | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | all | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_absent | first | 0/48 (0.000) | 0/0 (—) | 0/23 (0.000) |
| last_absent | middle | 1/33 (0.030) | 1/1 (1.000) | 1/25 (0.040) |
| last_absent | last | 0/48 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 1/81 (0.012) | 1/1 (1.000) | 1/48 (0.021) |
| last_absent | all | 1/129 (0.008) | 1/1 (1.000) | 1/48 (0.021) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 1.208 | 1.251 |
| Engine seconds | 1.209 | 1.251 |
| First wave before first token | 0.097 | 0.097 |
| First-wave decoding | 0.874 | 0.932 |
| Later waves | 0.236 | 0.300 |
| Answerer calls | 0.234 | 0.298 |
| Reader waves | 1.000 | 1.000 |
| Used reader tokens | 61.229 | 62.000 |
| Unused reader tokens | 0.000 | 0.000 |
| Answerer tokens | 11.604 | 16.000 |

Equal accuracy speed ratio 4.629 (nearest measured point, outside the reference range).

Equal time em ratio 0.067 (nearest measured point, outside the reference range).

A3 key sources question_reference 13, subject 21, supporting_title 14. Skipped items 2.

| A4′ board | Tasks | EM |
| --- | ---: | ---: |
| Empty | 0 | — |
| Right only | 0 | — |
| Right plus wrong | 0 | — |

Paired Δ⁺ —. Paired Δ⁻ —. c* —.
A4 record counts. Pending.
A3 minus A1 last-hop posting in wave 1 0.000 [0.000, 0.000].
A5 saved 0 of 128 training-pool rollouts.

## GPU lock time

| Job | Seconds |
| --- | ---: |
| logs/smoke_v4p_A1_gemma4_12b.log | 164 |
| logs/smoke_v4p_A1_qwen35_9b.log | 157 |
| logs/smoke_v4p_A3_gemma4_12b.log | 121 |
| logs/smoke_v4p_A3_qwen35_9b.log | 130 |
