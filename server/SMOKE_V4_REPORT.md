# I8 keyed-relay smoke

A5 uses training-pool positions 1025–1152 in registered order. A4 uses donors from the other A1 width because its registered slot precedes A2.

Accuracy differences subtract the named reference. Intervals resample problems 10,000 times. Answerer timing overlaps reader timing when they share a batch.

## qwen35_9b

Stage C parse gate (A1, both widths) 1865/2156 (0.865). Failed at 90%.

| Cell | Tasks | EM | F1 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1/k16 | 50 | 0.180 [0.080, 0.300] | 0.222 [0.119, 0.339] | -0.280 [-0.440, -0.120] | -0.273 [-0.432, -0.113] | -0.040 [-0.180, 0.100] | -0.069 [-0.219, 0.082] |
| A1/k4 | 50 | 0.080 [0.020, 0.160] | 0.146 [0.067, 0.237] | -0.380 [-0.520, -0.240] | -0.348 [-0.488, -0.210] | 0.080 [0.020, 0.160] | 0.063 [-0.010, 0.145] |
| A3/k16 | 48 | 0.188 [0.083, 0.306] | 0.249 [0.141, 0.368] | -0.250 [-0.426, -0.064] | -0.225 [-0.389, -0.058] | -0.021 [-0.167, 0.128] | -0.020 [-0.169, 0.133] |
| A2/k16 | 50 | 0.140 [0.060, 0.240] | 0.197 [0.103, 0.303] | -0.320 [-0.480, -0.160] | -0.298 [-0.451, -0.146] | -0.080 [-0.200, 0.020] | -0.094 [-0.214, 0.024] |

| Reference | Tasks | EM | F1 | Median seconds |
| --- | ---: | ---: | ---: | ---: |
| no_thinking | 50 | 0.280 [0.160, 0.400] | 0.379 [0.259, 0.504] | 0.332 |
| default | 50 | 0.460 [0.320, 0.600] | 0.495 [0.363, 0.628] | 4.821 |
| long_thinking | 50 | 0.480 [0.340, 0.620] | 0.588 [0.463, 0.711] | 62.612 |

| Cell | Last hop in wave 1 | Last hop by end | EM with last hop | EM without last hop | Parsed | Nonowner NONE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1/k16 | 4/50 (0.080) | 5/50 (0.100) | 5.0/5 (1.000) | 4.0/45 (0.089) | 1544/1792 (0.862) | 736/1502 (0.490) |
| A1/k4 | 1/50 (0.020) | 1/50 (0.020) | 1.0/1 (1.000) | 3.0/49 (0.061) | 321/364 (0.882) | 63/148 (0.426) |
| A3/k16 | 5/48 (0.104) | 5/48 (0.104) | 5.0/5 (1.000) | 4.0/43 (0.093) | 1284/1504 (0.854) | 418/1248 (0.335) |
| A2/k16 | 3/50 (0.060) | 5/50 (0.100) | 4.0/5 (0.800) | 3.0/45 (0.067) | 1590/1792 (0.887) | 277/728 (0.380) |

### A1/k16

Cache block requested 16, configured 528. KV group block sizes [528, 528, 528, 528]. Cached prompt tokens 38544/779814 (0.049). Reader caps reached 11.

Checks by condition. duplicate_pair 18, format 248, key_outside_paragraph 84, none 812, posted 147, sentence_missing 296, value_outside_sentence 187.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 51/112 (0.455) | 24/112 (0.214) | 24/51 (0.471) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 51/112 (0.455) | 24/112 (0.214) | 24/51 (0.471) |
| first | wave1 | 30/50 (0.600) | 22/50 (0.440) | 22/30 (0.733) |
| first | wave2 | 16/47 (0.340) | 2/47 (0.043) | 2/16 (0.125) |
| first | wave3 | 5/14 (0.357) | 0/14 (0.000) | 0/5 (0.000) |
| first | wave4 | 0/1 (0.000) | 0/1 (0.000) | 0/0 (—) |
| middle | all | 11/78 (0.141) | 5/78 (0.064) | 5/11 (0.455) |
| middle | guided | 1/13 (0.077) | 0/13 (0.000) | 0/1 (0.000) |
| middle | blind | 10/65 (0.154) | 5/65 (0.077) | 5/10 (0.500) |
| middle | wave1 | 7/33 (0.212) | 5/33 (0.152) | 5/7 (0.714) |
| middle | wave2 | 4/31 (0.129) | 0/31 (0.000) | 0/4 (0.000) |
| middle | wave3 | 0/12 (0.000) | 0/12 (0.000) | 0/0 (—) |
| middle | wave4 | 0/2 (0.000) | 0/2 (0.000) | 0/0 (—) |
| last | all | 12/112 (0.107) | 5/112 (0.045) | 5/12 (0.417) |
| last | guided | 2/21 (0.095) | 0/21 (0.000) | 0/2 (0.000) |
| last | blind | 10/91 (0.110) | 5/91 (0.055) | 5/10 (0.500) |
| last | wave1 | 5/50 (0.100) | 4/50 (0.080) | 4/5 (0.800) |
| last | wave2 | 5/47 (0.106) | 1/47 (0.021) | 1/5 (0.200) |
| last | wave3 | 2/14 (0.143) | 0/14 (0.000) | 0/2 (0.000) |
| last | wave4 | 0/1 (0.000) | 0/1 (0.000) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 0/50 (0.000) | 0/0 (—) | 0/24 (0.000) |
| all | middle | 1/33 (0.030) | 1/2 (0.500) | 1/5 (0.200) |
| all | last | 5/50 (0.100) | 5/5 (1.000) | 5/5 (1.000) |
| all | earlier | 1/83 (0.012) | 1/2 (0.500) | 1/29 (0.034) |
| all | all | 6/133 (0.045) | 6/7 (0.857) | 6/34 (0.176) |
| last_present | first | 0/5 (0.000) | 0/0 (—) | 0/3 (0.000) |
| last_present | middle | 0/1 (0.000) | 0/1 (0.000) | 0/0 (—) |
| last_present | last | 5/5 (1.000) | 5/5 (1.000) | 5/5 (1.000) |
| last_present | earlier | 0/6 (0.000) | 0/1 (0.000) | 0/3 (0.000) |
| last_present | all | 5/11 (0.455) | 5/5 (1.000) | 5/8 (0.625) |
| last_absent | first | 0/45 (0.000) | 0/0 (—) | 0/21 (0.000) |
| last_absent | middle | 1/32 (0.031) | 1/1 (1.000) | 1/5 (0.200) |
| last_absent | last | 0/45 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 1/77 (0.013) | 1/1 (1.000) | 1/26 (0.038) |
| last_absent | all | 1/122 (0.008) | 1/2 (0.500) | 1/26 (0.038) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 1.857 | 1.702 |
| Engine seconds | 1.945 | 1.775 |
| First wave before first token | 0.230 | 0.146 |
| First-wave decoding | 0.484 | 0.505 |
| Later waves | 1.142 | 0.949 |
| Answerer calls | 0.879 | 0.736 |
| Reader waves | 2.240 | 2.000 |
| Used reader tokens | 281.380 | 225.500 |
| Unused reader tokens | 90.460 | 0.000 |
| Answerer tokens | 8.920 | 8.500 |

Equal accuracy speed ratio 0.195 (nearest measured point, outside the reference range).

Equal time em ratio 0.537.

### A1/k4

Cache block requested 16, configured 528. KV group block sizes [528, 528, 528, 528]. Cached prompt tokens 83424/344124 (0.242). Reader caps reached 3.

Checks by condition. duplicate_pair 9, duplicate_reader_value 5, format 43, key_outside_paragraph 25, none 113, posted 62, sentence_missing 1, value_outside_sentence 106.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 45/91 (0.495) | 21/91 (0.231) | 21/45 (0.467) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 45/91 (0.495) | 21/91 (0.231) | 21/45 (0.467) |
| first | wave1 | 28/50 (0.560) | 20/50 (0.400) | 20/28 (0.714) |
| first | wave2 | 14/34 (0.412) | 1/34 (0.029) | 1/14 (0.071) |
| first | wave3 | 2/6 (0.333) | 0/6 (0.000) | 0/2 (0.000) |
| first | wave4 | 1/1 (1.000) | 0/1 (0.000) | 0/1 (0.000) |
| middle | all | 12/64 (0.188) | 4/64 (0.062) | 4/12 (0.333) |
| middle | guided | 2/18 (0.111) | 0/18 (0.000) | 0/2 (0.000) |
| middle | blind | 10/46 (0.217) | 4/46 (0.087) | 4/10 (0.400) |
| middle | wave1 | 7/33 (0.212) | 4/33 (0.121) | 4/7 (0.571) |
| middle | wave2 | 3/23 (0.130) | 0/23 (0.000) | 0/3 (0.000) |
| middle | wave3 | 2/7 (0.286) | 0/7 (0.000) | 0/2 (0.000) |
| middle | wave4 | 0/1 (0.000) | 0/1 (0.000) | 0/0 (—) |
| last | all | 5/91 (0.055) | 1/91 (0.011) | 1/5 (0.200) |
| last | guided | 2/14 (0.143) | 0/14 (0.000) | 0/2 (0.000) |
| last | blind | 3/77 (0.039) | 1/77 (0.013) | 1/3 (0.333) |
| last | wave1 | 1/50 (0.020) | 1/50 (0.020) | 1/1 (1.000) |
| last | wave2 | 4/34 (0.118) | 0/34 (0.000) | 0/4 (0.000) |
| last | wave3 | 0/6 (0.000) | 0/6 (0.000) | 0/0 (—) |
| last | wave4 | 0/1 (0.000) | 0/1 (0.000) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 0/50 (0.000) | 0/0 (—) | 0/21 (0.000) |
| all | middle | 0/33 (0.000) | 0/0 (—) | 0/4 (0.000) |
| all | last | 1/50 (0.020) | 1/1 (1.000) | 1/1 (1.000) |
| all | earlier | 0/83 (0.000) | 0/0 (—) | 0/25 (0.000) |
| all | all | 1/133 (0.008) | 1/1 (1.000) | 1/26 (0.038) |
| last_present | first | 0/1 (0.000) | 0/0 (—) | 0/0 (—) |
| last_present | middle | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | last | 1/1 (1.000) | 1/1 (1.000) | 1/1 (1.000) |
| last_present | earlier | 0/1 (0.000) | 0/0 (—) | 0/0 (—) |
| last_present | all | 1/2 (0.500) | 1/1 (1.000) | 1/1 (1.000) |
| last_absent | first | 0/49 (0.000) | 0/0 (—) | 0/21 (0.000) |
| last_absent | middle | 0/33 (0.000) | 0/0 (—) | 0/4 (0.000) |
| last_absent | last | 0/49 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 0/82 (0.000) | 0/0 (—) | 0/25 (0.000) |
| last_absent | all | 0/131 (0.000) | 0/0 (—) | 0/25 (0.000) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 0.992 | 0.922 |
| Engine seconds | 1.049 | 1.042 |
| First wave before first token | 0.282 | 0.266 |
| First-wave decoding | 0.261 | 0.258 |
| Later waves | 0.449 | 0.316 |
| Answerer calls | 0.336 | 0.299 |
| Reader waves | 1.820 | 2.000 |
| Used reader tokens | 68.340 | 58.000 |
| Unused reader tokens | 22.000 | 0.000 |
| Answerer tokens | 7.760 | 7.000 |

Equal accuracy speed ratio 0.360 (nearest measured point, outside the reference range).

Equal time em ratio 0.263.

### A3/k16

Cache block requested 16, configured 528. KV group block sizes [528, 528, 528, 528]. Cached prompt tokens 34848/685567 (0.051). Reader caps reached 12.

Checks by condition. duplicate_pair 9, duplicate_reader_value 5, format 220, key_outside_paragraph 43, none 488, posted 74, sentence_missing 402, value_outside_sentence 263.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 26/94 (0.277) | 3/94 (0.032) | 3/26 (0.115) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 26/94 (0.277) | 3/94 (0.032) | 3/26 (0.115) |
| first | wave1 | 16/48 (0.333) | 2/48 (0.042) | 2/16 (0.125) |
| first | wave2 | 5/33 (0.152) | 1/33 (0.030) | 1/5 (0.200) |
| first | wave3 | 5/11 (0.455) | 0/11 (0.000) | 0/5 (0.000) |
| first | wave4 | 0/2 (0.000) | 0/2 (0.000) | 0/0 (—) |
| middle | all | 13/75 (0.173) | 0/75 (0.000) | 0/13 (0.000) |
| middle | guided | 1/4 (0.250) | 0/4 (0.000) | 0/1 (0.000) |
| middle | blind | 12/71 (0.169) | 0/71 (0.000) | 0/12 (0.000) |
| middle | wave1 | 7/33 (0.212) | 0/33 (0.000) | 0/7 (0.000) |
| middle | wave2 | 3/24 (0.125) | 0/24 (0.000) | 0/3 (0.000) |
| middle | wave3 | 2/14 (0.143) | 0/14 (0.000) | 0/2 (0.000) |
| middle | wave4 | 1/4 (0.250) | 0/4 (0.000) | 0/1 (0.000) |
| last | all | 16/94 (0.170) | 5/94 (0.053) | 5/16 (0.312) |
| last | guided | 16/94 (0.170) | 5/94 (0.053) | 5/16 (0.312) |
| last | blind | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave1 | 11/48 (0.229) | 5/48 (0.104) | 5/11 (0.455) |
| last | wave2 | 4/33 (0.121) | 0/33 (0.000) | 0/4 (0.000) |
| last | wave3 | 1/11 (0.091) | 0/11 (0.000) | 0/1 (0.000) |
| last | wave4 | 0/2 (0.000) | 0/2 (0.000) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 5/48 (0.104) | 5/5 (1.000) | 5/26 (0.192) |
| all | middle | 1/33 (0.030) | 1/1 (1.000) | 1/25 (0.040) |
| all | last | 5/48 (0.104) | 5/5 (1.000) | 5/5 (1.000) |
| all | earlier | 6/81 (0.074) | 6/6 (1.000) | 6/51 (0.118) |
| all | all | 11/129 (0.085) | 11/12 (0.917) | 11/56 (0.196) |
| last_present | first | 5/5 (1.000) | 5/5 (1.000) | 5/5 (1.000) |
| last_present | middle | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last_present | last | 5/5 (1.000) | 5/5 (1.000) | 5/5 (1.000) |
| last_present | earlier | 5/5 (1.000) | 5/5 (1.000) | 5/5 (1.000) |
| last_present | all | 10/10 (1.000) | 10/10 (1.000) | 10/10 (1.000) |
| last_absent | first | 0/43 (0.000) | 0/0 (—) | 0/21 (0.000) |
| last_absent | middle | 1/33 (0.030) | 1/1 (1.000) | 1/25 (0.040) |
| last_absent | last | 0/43 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 1/76 (0.013) | 1/1 (1.000) | 1/46 (0.022) |
| last_absent | all | 1/119 (0.008) | 1/2 (0.500) | 1/46 (0.022) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 1.642 | 1.559 |
| Engine seconds | 1.715 | 1.709 |
| First wave before first token | 0.246 | 0.119 |
| First-wave decoding | 0.503 | 0.581 |
| Later waves | 0.893 | 0.800 |
| Answerer calls | 0.694 | 0.687 |
| Reader waves | 1.958 | 2.000 |
| Used reader tokens | 293.688 | 239.000 |
| Unused reader tokens | 83.167 | 0.000 |
| Answerer tokens | 8.354 | 8.000 |

Equal accuracy speed ratio 0.213 (nearest measured point, outside the reference range).

Equal time em ratio 0.570.

A3 key sources question_reference 13, subject 21, supporting_title 14. Skipped items 2.

### A2/k16

Cache block requested 16, configured 528. KV group block sizes [528, 528, 528, 528]. Cached prompt tokens 1057584/1737412 (0.609). Reader caps reached 18.

Checks by condition. duplicate_pair 119, duplicate_reader_value 2, format 202, key_outside_paragraph 131, none 540, posted 157, sentence_missing 32, value_outside_sentence 609.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 160/448 (0.357) | 37/448 (0.083) | 37/160 (0.231) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 160/448 (0.357) | 37/448 (0.083) | 37/160 (0.231) |
| first | wave1 | 88/200 (0.440) | 32/200 (0.160) | 32/88 (0.364) |
| first | wave2 | 56/188 (0.298) | 5/188 (0.027) | 5/56 (0.089) |
| first | wave3 | 16/56 (0.286) | 0/56 (0.000) | 0/16 (0.000) |
| first | wave4 | 0/4 (0.000) | 0/4 (0.000) | 0/0 (—) |
| middle | all | 57/316 (0.180) | 14/316 (0.044) | 14/57 (0.246) |
| middle | guided | 14/96 (0.146) | 3/96 (0.031) | 3/14 (0.214) |
| middle | blind | 43/220 (0.195) | 11/220 (0.050) | 11/43 (0.256) |
| middle | wave1 | 21/132 (0.159) | 8/132 (0.061) | 8/21 (0.381) |
| middle | wave2 | 26/132 (0.197) | 5/132 (0.038) | 5/26 (0.192) |
| middle | wave3 | 9/48 (0.188) | 1/48 (0.021) | 1/9 (0.111) |
| middle | wave4 | 1/4 (0.250) | 0/4 (0.000) | 0/1 (0.000) |
| last | all | 41/448 (0.092) | 6/448 (0.013) | 6/41 (0.146) |
| last | guided | 18/96 (0.188) | 1/96 (0.010) | 1/18 (0.056) |
| last | blind | 23/352 (0.065) | 5/352 (0.014) | 5/23 (0.217) |
| last | wave1 | 10/200 (0.050) | 4/200 (0.020) | 4/10 (0.400) |
| last | wave2 | 28/188 (0.149) | 2/188 (0.011) | 2/28 (0.071) |
| last | wave3 | 3/56 (0.054) | 0/56 (0.000) | 0/3 (0.000) |
| last | wave4 | 0/4 (0.000) | 0/4 (0.000) | 0/0 (—) |

| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |
| --- | --- | ---: | ---: | ---: |
| all | first | 1/50 (0.020) | 2/4 (0.500) | 2/37 (0.054) |
| all | middle | 0/33 (0.000) | 0/1 (0.000) | 0/14 (0.000) |
| all | last | 5/50 (0.100) | 6/6 (1.000) | 6/6 (1.000) |
| all | earlier | 1/83 (0.012) | 2/5 (0.400) | 2/51 (0.039) |
| all | all | 6/133 (0.045) | 8/8 (1.000) | 8/57 (0.140) |
| last_present | first | 1/5 (0.200) | 2/4 (0.500) | 2/5 (0.400) |
| last_present | middle | 0/2 (0.000) | 0/1 (0.000) | 0/0 (—) |
| last_present | last | 5/5 (1.000) | 6/6 (1.000) | 6/6 (1.000) |
| last_present | earlier | 1/7 (0.143) | 2/5 (0.400) | 2/5 (0.400) |
| last_present | all | 6/12 (0.500) | 8/8 (1.000) | 8/11 (0.727) |
| last_absent | first | 0/45 (0.000) | 0/0 (—) | 0/32 (0.000) |
| last_absent | middle | 0/31 (0.000) | 0/0 (—) | 0/14 (0.000) |
| last_absent | last | 0/45 (0.000) | 0/0 (—) | 0/0 (—) |
| last_absent | earlier | 0/76 (0.000) | 0/0 (—) | 0/46 (0.000) |
| last_absent | all | 0/121 (0.000) | 0/0 (—) | 0/46 (0.000) |

| Timing and tokens | Mean | Median |
| --- | ---: | ---: |
| Task seconds | 1.746 | 1.570 |
| Engine seconds | 1.857 | 1.736 |
| First wave before first token | 0.261 | 0.252 |
| First-wave decoding | 0.540 | 0.543 |
| Later waves | 0.945 | 0.780 |
| Answerer calls | 0.698 | 0.625 |
| Reader waves | 2.240 | 2.000 |
| Used reader tokens | 309.040 | 252.000 |
| Unused reader tokens | 139.580 | 201.500 |
| Answerer tokens | 8.380 | 8.000 |

Equal accuracy speed ratio 0.211 (nearest measured point, outside the reference range).

Equal time em ratio 0.425.

A4 paired tasks 0. Original EM —. EM with added card —. Paired change —.
A4 record counts. last_hop_absent 94, no_donor 6.
A3 minus A1 last-hop posting in wave 1 0.021 [-0.065, 0.111].
A5 saved 128 of 128 training-pool rollouts.

Predictions. S1 fail, S2 pass, S3 fail, S4 fail, S5 pass.

## gemma4_12b

Stage C parse gate (A1, both widths) 965/1000 (0.965). Passed at 90%.

| Cell | Tasks | EM | F1 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1/k16 | 50 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.520 [-0.660, -0.380] | -0.691 [-0.800, -0.577] | -0.240 [-0.360, -0.120] | -0.310 [-0.435, -0.190] |
| A1/k4 | 50 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.520 [-0.660, -0.380] | -0.691 [-0.800, -0.577] | -0.220 [-0.340, -0.120] | -0.279 [-0.404, -0.166] |
| A3/k16 | 48 | 0.042 [0.000, 0.104] | 0.058 [0.006, 0.126] | -0.500 [-0.660, -0.333] | -0.631 [-0.756, -0.501] | -0.208 [-0.340, -0.083] | -0.234 [-0.363, -0.104] |
| A2/k16 | 50 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.520 [-0.660, -0.380] | -0.691 [-0.800, -0.577] | -0.240 [-0.360, -0.120] | -0.310 [-0.435, -0.190] |

| Reference | Tasks | EM | F1 | Median seconds |
| --- | ---: | ---: | ---: | ---: |
| no_thinking | 50 | 0.620 [0.480, 0.760] | 0.718 [0.602, 0.826] | 5.232 |
| default | 50 | 0.520 [0.380, 0.660] | 0.691 [0.577, 0.800] | 5.789 |
| long_thinking | 50 | 0.560 [0.420, 0.700] | 0.726 [0.614, 0.832] | 44.367 |

| Cell | Last hop in wave 1 | Last hop by end | EM with last hop | EM without last hop | Parsed | Nonowner NONE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1/k16 | 0/50 (0.000) | 0/50 (0.000) | 0/0 (—) | 0.0/50 (0.000) | 788/800 (0.985) | 667/672 (0.993) |
| A1/k4 | 0/50 (0.000) | 0/50 (0.000) | 0/0 (—) | 0.0/50 (0.000) | 177/200 (0.885) | 80/83 (0.964) |
| A3/k16 | 0/48 (0.000) | 0/48 (0.000) | 0/0 (—) | 2.0/48 (0.042) | 743/768 (0.967) | 632/644 (0.981) |
| A2/k16 | 0/50 (0.000) | 0/50 (0.000) | 0/0 (—) | 0.0/50 (0.000) | 706/800 (0.882) | 319/332 (0.961) |

### A1/k16

Cache block requested 16, configured 16. KV group block sizes [16, 16, 16, 16, 16, 64]. Cached prompt tokens 2048/267252 (0.008). Reader caps reached 1.

Checks by condition. format 12, none 788.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 3/50 (0.060) | 0/50 (0.000) | 0/3 (0.000) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 3/50 (0.060) | 0/50 (0.000) | 0/3 (0.000) |
| first | wave1 | 3/50 (0.060) | 0/50 (0.000) | 0/3 (0.000) |
| first | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 2/33 (0.061) | 0/33 (0.000) | 0/2 (0.000) |
| middle | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | blind | 2/33 (0.061) | 0/33 (0.000) | 0/2 (0.000) |
| middle | wave1 | 2/33 (0.061) | 0/33 (0.000) | 0/2 (0.000) |
| middle | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 0/50 (0.000) | 0/50 (0.000) | 0/0 (—) |
| last | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | blind | 0/50 (0.000) | 0/50 (0.000) | 0/0 (—) |
| last | wave1 | 0/50 (0.000) | 0/50 (0.000) | 0/0 (—) |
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
| Task seconds | 1.048 | 0.974 |
| Engine seconds | 1.049 | 0.975 |
| First wave before first token | 0.130 | 0.117 |
| First-wave decoding | 0.597 | 0.532 |
| Later waves | 0.318 | 0.317 |
| Answerer calls | 0.316 | 0.316 |
| Reader waves | 1.000 | 1.000 |
| Used reader tokens | 36.260 | 32.000 |
| Unused reader tokens | 0.000 | 0.000 |
| Answerer tokens | 15.980 | 16.000 |

Equal accuracy speed ratio 5.941 (nearest measured point, outside the reference range).

Equal time em ratio 0.000 (nearest measured point, outside the reference range).

### A1/k4

Cache block requested 16, configured 16. KV group block sizes [16, 16, 16, 16, 16, 64]. Cached prompt tokens 256/175908 (0.001). Reader caps reached 3.

Checks by condition. format 23, none 177.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 7/50 (0.140) | 0/50 (0.000) | 0/7 (0.000) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 7/50 (0.140) | 0/50 (0.000) | 0/7 (0.000) |
| first | wave1 | 7/50 (0.140) | 0/50 (0.000) | 0/7 (0.000) |
| first | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 2/33 (0.061) | 0/33 (0.000) | 0/2 (0.000) |
| middle | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | blind | 2/33 (0.061) | 0/33 (0.000) | 0/2 (0.000) |
| middle | wave1 | 2/33 (0.061) | 0/33 (0.000) | 0/2 (0.000) |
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
| Task seconds | 0.924 | 0.829 |
| Engine seconds | 0.925 | 0.829 |
| First wave before first token | 0.185 | 0.140 |
| First-wave decoding | 0.422 | 0.341 |
| Later waves | 0.316 | 0.317 |
| Answerer calls | 0.315 | 0.316 |
| Reader waves | 1.000 | 1.000 |
| Used reader tokens | 17.080 | 8.000 |
| Unused reader tokens | 0.000 | 0.000 |
| Answerer tokens | 16.000 | 16.000 |

Equal accuracy speed ratio 6.984 (nearest measured point, outside the reference range).

Equal time em ratio 0.000 (nearest measured point, outside the reference range).

### A3/k16

Cache block requested 16, configured 16. KV group block sizes [16, 16, 16, 16, 16, 64]. Cached prompt tokens 1856/297598 (0.006). Reader caps reached 2.

Checks by condition. format 25, none 743.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 0/48 (0.000) | 0/48 (0.000) | 0/0 (—) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 0/48 (0.000) | 0/48 (0.000) | 0/0 (—) |
| first | wave1 | 0/48 (0.000) | 0/48 (0.000) | 0/0 (—) |
| first | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 0/33 (0.000) | 0/33 (0.000) | 0/0 (—) |
| middle | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | blind | 0/33 (0.000) | 0/33 (0.000) | 0/0 (—) |
| middle | wave1 | 0/33 (0.000) | 0/33 (0.000) | 0/0 (—) |
| middle | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 7/48 (0.146) | 0/48 (0.000) | 0/7 (0.000) |
| last | guided | 7/48 (0.146) | 0/48 (0.000) | 0/7 (0.000) |
| last | blind | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | wave1 | 7/48 (0.146) | 0/48 (0.000) | 0/7 (0.000) |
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
| Task seconds | 1.126 | 1.101 |
| Engine seconds | 1.127 | 1.102 |
| First wave before first token | 0.133 | 0.127 |
| First-wave decoding | 0.746 | 0.658 |
| Later waves | 0.245 | 0.314 |
| Answerer calls | 0.243 | 0.312 |
| Reader waves | 1.000 | 1.000 |
| Used reader tokens | 41.562 | 32.000 |
| Unused reader tokens | 0.000 | 0.000 |
| Answerer tokens | 11.500 | 16.000 |

Equal accuracy speed ratio 5.259 (nearest measured point, outside the reference range).

Equal time em ratio 0.067 (nearest measured point, outside the reference range).

A3 key sources question_reference 13, subject 21, supporting_title 14. Skipped items 2.

### A2/k16

Cache block requested 16, configured 16. KV group block sizes [16, 16, 16, 16, 16, 64]. Cached prompt tokens 495424/692316 (0.716). Reader caps reached 14.

Checks by condition. format 94, none 706.

| Hop | Outputs | Fact written | Fact posted | Posted given written |
| --- | --- | ---: | ---: | ---: |
| first | all | 37/200 (0.185) | 0/200 (0.000) | 0/37 (0.000) |
| first | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | blind | 37/200 (0.185) | 0/200 (0.000) | 0/37 (0.000) |
| first | wave1 | 37/200 (0.185) | 0/200 (0.000) | 0/37 (0.000) |
| first | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| first | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | all | 11/132 (0.083) | 0/132 (0.000) | 0/11 (0.000) |
| middle | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | blind | 11/132 (0.083) | 0/132 (0.000) | 0/11 (0.000) |
| middle | wave1 | 11/132 (0.083) | 0/132 (0.000) | 0/11 (0.000) |
| middle | wave2 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave3 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| middle | wave4 | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | all | 8/200 (0.040) | 0/200 (0.000) | 0/8 (0.000) |
| last | guided | 0/0 (—) | 0/0 (—) | 0/0 (—) |
| last | blind | 8/200 (0.040) | 0/200 (0.000) | 0/8 (0.000) |
| last | wave1 | 8/200 (0.040) | 0/200 (0.000) | 0/8 (0.000) |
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
| Task seconds | 1.085 | 1.123 |
| Engine seconds | 1.086 | 1.123 |
| First wave before first token | 0.137 | 0.122 |
| First-wave decoding | 0.635 | 0.684 |
| Later waves | 0.312 | 0.313 |
| Answerer calls | 0.310 | 0.312 |
| Reader waves | 1.000 | 1.000 |
| Used reader tokens | 71.740 | 49.000 |
| Unused reader tokens | 0.000 | 0.000 |
| Answerer tokens | 16.000 | 16.000 |

Equal accuracy speed ratio 5.155 (nearest measured point, outside the reference range).

Equal time em ratio 0.000 (nearest measured point, outside the reference range).

A4 paired tasks 0. Original EM —. EM with added card —. Paired change —.
A4 record counts. last_hop_absent 100.
A3 minus A1 last-hop posting in wave 1 0.000 [0.000, 0.000].
A5 saved 0 of 128 training-pool rollouts.

Predictions. S1 undefined, S3 fail, S4 undefined, S5 fail.

## GPU lock time

| Job | Seconds |
| --- | ---: |
| logs/smoke_v4_A1_gemma4_12b.log | 183 |
| logs/smoke_v4_A1_qwen35_9b.log | 234 |
| logs/smoke_v4_A2_gemma4_12b.log | 122 |
| logs/smoke_v4_A2_qwen35_9b.log | 155 |
| logs/smoke_v4_A3_gemma4_12b.log | 129 |
| logs/smoke_v4_A3_qwen35_9b.log | 140 |
| logs/smoke_v4_A4_gemma4_12b.log | 76 |
| logs/smoke_v4_A4_qwen35_9b.log | 80 |
| logs/smoke_v4_A5_qwen35_9b.log | 381 |
