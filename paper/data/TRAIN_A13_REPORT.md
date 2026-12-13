# Amendment 13 — Stage D

Stage D uses I8‴ frontier readers. Amendment 14 arm OA shares its LoRA adapter with the answerer. The other arms use a frozen answerer. D0 (c) keeps I8″ prompts and readers and moves the answerer ahead of the later reader batches.

Under A44, text reach and frontier matching include paragraph titles. Arm O's seeded training injections use the first posted predecessor directly linked to the title of an alias card. Injected cards start on the wave-1 board and cannot activate the wave-2 frontier on their own.

Accuracy and paired differences include 95% bootstrap intervals over development tasks.

Cross-arm speed comparisons use the common-session timing table. The original task times remain in the evaluation tables for the registered criteria and run history.

## qwen35_9b

GPU lock time is 14,613 of 43,200 seconds.

| Readout | EM | F1 | Mean task s | Last hop | EM with last hop | EM without last hop | Relay fill | Answerer calls | Posted cards | Prompt | Cached | Completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 (a) | 0.240 [0.120, 0.360] | 0.322 [0.206, 0.443] | 1.002 | 10/50 | 7/10 | 5/40 | 2/42 | 1.000 | 4.560 | 6318.180 | 242.880 | 114.420 |
| D0 (b) | 0.380 [0.240, 0.520] | 0.438 [0.308, 0.568] | 1.548 | 26/50 | 16/26 | 3/24 | 5/29 | 1.160 | 12.260 | 10885.560 | 2101.440 | 163.560 |
| D0 (c) | 0.340 [0.220, 0.480] | 0.415 [0.288, 0.545] | 1.420 | 24/50 | 15/24 | 2/26 | 1/27 | 1.340 | 12.720 | 11331.440 | 1700.160 | 166.560 |
| O u2 ungated | 0.400 [0.260, 0.540] | 0.461 [0.329, 0.595] | 1.123 | 22/50 | 18/22 | 2/28 | 7/35 | 1.060 | 5.580 | 7318.920 | 506.880 | 91.960 |
| O u2 gated | 0.440 [0.300, 0.580] | 0.501 [0.371, 0.636] | 1.104 | 23/50 | 20/23 | 2/27 | 8/35 | 1.040 | 5.560 | 7149.980 | 454.080 | 91.760 |
| O u4 ungated | 0.420 [0.280, 0.560] | 0.484 [0.353, 0.614] | 1.026 | 21/50 | 17/21 | 4/29 | 3/32 | 1.100 | 4.340 | 6968.940 | 432.960 | 74.800 |
| O u4 gated | 0.420 [0.280, 0.560] | 0.485 [0.355, 0.616] | 1.021 | 21/50 | 17/21 | 4/29 | 3/32 | 1.080 | 4.380 | 6997.900 | 432.960 | 74.400 |
| OA u2 ungated | 0.420 [0.280, 0.560] | 0.469 [0.339, 0.604] | 1.080 | 24/50 | 19/24 | 2/26 | 8/34 | 1.020 | 4.340 | 6435.500 | 348.480 | 80.120 |
| OA u2 gated | 0.460 [0.320, 0.600] | 0.486 [0.354, 0.620] | 1.086 | 24/50 | 19/24 | 4/26 | 8/34 | 1.040 | 4.540 | 6542.040 | 401.280 | 81.860 |
| OA u4 ungated | 0.440 [0.300, 0.580] | 0.465 [0.333, 0.600] | 1.100 | 23/50 | 18/23 | 4/27 | 4/31 | 1.120 | 5.060 | 7602.640 | 887.040 | 79.640 |
| OA u4 gated | 0.440 [0.300, 0.580] | 0.465 [0.333, 0.603] | 1.096 | 22/50 | 17/22 | 5/28 | 3/31 | 1.100 | 5.000 | 7690.840 | 971.520 | 79.580 |
| GT u2 ungated | 0.260 [0.140, 0.380] | 0.344 [0.230, 0.468] | 1.168 | 12/50 | 8/12 | 5/38 | 4/42 | 1.000 | 5.140 | 6677.840 | 390.720 | 113.660 |
| GT u4 ungated | 0.300 [0.180, 0.440] | 0.345 [0.226, 0.475] | 1.270 | 13/50 | 8/13 | 7/37 | 4/41 | 1.100 | 5.680 | 7699.020 | 865.920 | 123.920 |
| MC u2 ungated | 0.340 [0.220, 0.480] | 0.380 [0.254, 0.514] | 1.645 | 21/50 | 15/21 | 2/29 | 3/32 | 1.080 | 10.560 | 9607.080 | 1647.360 | 187.480 |
| MC u4 ungated | 0.380 [0.240, 0.520] | 0.470 [0.342, 0.598] | 1.918 | 25/50 | 15/25 | 4/25 | 4/29 | 1.140 | 15.580 | 13137.960 | 3632.640 | 255.520 |
| MX u2 ungated | 0.320 [0.200, 0.460] | 0.383 [0.260, 0.514] | 1.217 | 10/50 | 9/10 | 7/40 | 1/41 | 1.040 | 4.820 | 6590.280 | 285.120 | 118.080 |
| MX u4 ungated | 0.260 [0.140, 0.380] | 0.338 [0.222, 0.464] | 1.234 | 11/50 | 9/11 | 4/39 | 1/40 | 1.000 | 5.440 | 6697.960 | 295.680 | 126.340 |
| SF u2 ungated | 0.280 [0.160, 0.420] | 0.366 [0.249, 0.492] | 1.217 | 12/50 | 9/12 | 5/38 | 3/41 | 1.040 | 5.180 | 6617.960 | 211.200 | 119.920 |
| SF u4 ungated | 0.280 [0.160, 0.420] | 0.361 [0.243, 0.489] | 1.300 | 12/50 | 8/12 | 6/38 | 3/41 | 1.040 | 5.680 | 7011.820 | 390.720 | 132.740 |
| 1A u2 ungated | 0.500 [0.360, 0.640] | 0.544 [0.407, 0.676] | — | — | — | — | — | — | — | — | — | — |
| 1A u4 ungated | 0.420 [0.280, 0.560] | 0.497 [0.371, 0.623] | — | — | — | — | — | — | — | — | — | — |

Shared update 0 is D0 (a) at 0.240 EM.

The frozen one-agent default scored 0.460 EM at 8.220 mean seconds over 50 tasks. The 1A updates are reused from Amendment 12 where available.

Arms with four completed updates and both evaluations are O, OA, GT, MC, MX, SF.

| Readout | Tasks | Hop facts among posted cards | Last hop after wave 1 | Mean reader waves | Median task s | Evaluation GPU s | Reader cap cuts | Answerer cap cuts | Unparsable answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 (a) | 50 | 53/228 (0.232) | 8/50 (0.160) | 1.760 | 0.948 | 50.160 | 31/924 (0.034) | 1/50 (0.020) | 0/50 (0.000) |
| D0 (b) | 50 | 80/613 (0.131) | 21/50 (0.420) | 2.100 | 1.469 | 77.453 | 29/1092 (0.027) | 3/58 (0.052) | 0/50 (0.000) |
| D0 (c) | 50 | 70/636 (0.110) | 23/50 (0.460) | 1.340 | 0.882 | 71.055 | 26/1072 (0.024) | 3/67 (0.045) | 1/50 (0.020) |
| O u2 ungated | 50 | 64/279 (0.229) | 15/50 (0.300) | 1.780 | 0.968 | 56.201 | 10/972 (0.010) | 4/53 (0.075) | 0/50 (0.000) |
| O u2 gated | 50 | 63/278 (0.227) | 15/50 (0.300) | 1.760 | 0.957 | 55.255 | 10/963 (0.010) | 4/52 (0.077) | 0/50 (0.000) |
| O u4 ungated | 50 | 51/217 (0.235) | 18/50 (0.360) | 1.760 | 0.838 | 51.309 | 2/959 (0.002) | 3/55 (0.055) | 0/50 (0.000) |
| O u4 gated | 50 | 51/219 (0.233) | 18/50 (0.360) | 1.740 | 0.845 | 51.073 | 2/961 (0.002) | 1/54 (0.019) | 0/50 (0.000) |
| OA u2 ungated | 50 | 58/217 (0.267) | 16/50 (0.320) | 1.720 | 0.980 | 54.028 | 10/933 (0.011) | 3/51 (0.059) | 0/50 (0.000) |
| OA u2 gated | 50 | 59/227 (0.260) | 16/50 (0.320) | 1.740 | 0.975 | 54.351 | 11/937 (0.012) | 3/52 (0.058) | 0/50 (0.000) |
| OA u4 ungated | 50 | 52/253 (0.206) | 19/50 (0.380) | 1.800 | 0.934 | 55.013 | 2/980 (0.002) | 1/56 (0.018) | 0/50 (0.000) |
| OA u4 gated | 50 | 49/250 (0.196) | 19/50 (0.380) | 1.760 | 0.943 | 54.855 | 2/981 (0.002) | 1/55 (0.018) | 0/50 (0.000) |
| GT u2 ungated | 50 | 58/257 (0.226) | 8/50 (0.160) | 1.760 | 1.096 | 58.429 | 20/940 (0.021) | 2/50 (0.040) | 0/50 (0.000) |
| GT u4 ungated | 50 | 63/284 (0.222) | 9/50 (0.180) | 1.880 | 1.135 | 63.547 | 20/993 (0.020) | 2/55 (0.036) | 0/50 (0.000) |
| MC u2 ungated | 50 | 80/528 (0.152) | 18/50 (0.360) | 2.000 | 1.654 | 82.283 | 67/1046 (0.064) | 3/54 (0.056) | 0/50 (0.000) |
| MC u4 ungated | 50 | 101/779 (0.130) | 21/50 (0.420) | 2.080 | 1.873 | 95.925 | 105/1141 (0.092) | 2/57 (0.035) | 0/50 (0.000) |
| MX u2 ungated | 50 | 55/241 (0.228) | 9/50 (0.180) | 1.800 | 1.183 | 60.864 | 22/940 (0.023) | 1/52 (0.019) | 0/50 (0.000) |
| MX u4 ungated | 50 | 60/272 (0.221) | 10/50 (0.200) | 1.840 | 1.151 | 61.754 | 24/945 (0.025) | 1/50 (0.020) | 0/50 (0.000) |
| SF u2 ungated | 50 | 56/259 (0.216) | 9/50 (0.180) | 1.820 | 1.143 | 60.896 | 25/939 (0.027) | 1/52 (0.019) | 0/50 (0.000) |
| SF u4 ungated | 50 | 62/284 (0.218) | 9/50 (0.180) | 1.840 | 1.225 | 65.030 | 30/954 (0.031) | 2/52 (0.038) | 0/50 (0.000) |

| Readout | ΔEM vs D0 (a) | ΔEM vs one-agent default | ΔF1 vs one-agent default | ΔEM vs I7 | ΔF1 vs I7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| O u2 ungated | 0.160 [0.020, 0.300] | -0.060 [-0.220, 0.100] | -0.034 [-0.181, 0.114] | 0.180 [0.020, 0.340] | 0.170 [0.016, 0.322] |
| O u2 gated | 0.200 [0.060, 0.340] | -0.020 [-0.180, 0.140] | 0.006 [-0.142, 0.154] | 0.220 [0.060, 0.380] | 0.210 [0.057, 0.360] |
| O u4 ungated | 0.180 [0.040, 0.320] | -0.040 [-0.200, 0.120] | -0.011 [-0.174, 0.148] | 0.200 [0.080, 0.320] | 0.193 [0.077, 0.315] |
| O u4 gated | 0.180 [0.040, 0.320] | -0.040 [-0.200, 0.120] | -0.009 [-0.172, 0.150] | 0.200 [0.080, 0.320] | 0.194 [0.079, 0.316] |
| OA u2 ungated | 0.180 [0.060, 0.300] | -0.040 [-0.200, 0.120] | -0.026 [-0.169, 0.117] | 0.200 [0.080, 0.320] | 0.178 [0.043, 0.315] |
| OA u2 gated | 0.220 [0.100, 0.340] | 0.000 [-0.160, 0.160] | -0.009 [-0.163, 0.142] | 0.240 [0.120, 0.360] | 0.195 [0.071, 0.323] |
| OA u4 ungated | 0.200 [0.060, 0.340] | -0.020 [-0.180, 0.140] | -0.029 [-0.185, 0.124] | 0.220 [0.080, 0.360] | 0.174 [0.033, 0.317] |
| OA u4 gated | 0.200 [0.060, 0.340] | -0.020 [-0.180, 0.120] | -0.029 [-0.177, 0.115] | 0.220 [0.080, 0.360] | 0.174 [0.040, 0.311] |
| GT u2 ungated | 0.020 [-0.060, 0.100] | -0.200 [-0.360, -0.040] | -0.150 [-0.305, 0.002] | 0.040 [-0.100, 0.180] | 0.053 [-0.087, 0.196] |
| GT u4 ungated | 0.060 [-0.040, 0.160] | -0.160 [-0.320, 0.000] | -0.150 [-0.304, 0.002] | 0.080 [-0.080, 0.240] | 0.054 [-0.102, 0.209] |
| MC u2 ungated | 0.100 [-0.020, 0.220] | -0.120 [-0.280, 0.040] | -0.114 [-0.256, 0.026] | 0.120 [-0.040, 0.280] | 0.089 [-0.068, 0.242] |
| MC u4 ungated | 0.140 [-0.020, 0.300] | -0.080 [-0.260, 0.100] | -0.025 [-0.173, 0.124] | 0.160 [0.020, 0.300] | 0.179 [0.050, 0.310] |
| MX u2 ungated | 0.080 [0.000, 0.180] | -0.140 [-0.300, 0.020] | -0.112 [-0.267, 0.042] | 0.100 [-0.060, 0.240] | 0.092 [-0.058, 0.241] |
| MX u4 ungated | 0.020 [-0.060, 0.100] | -0.200 [-0.360, -0.040] | -0.156 [-0.314, -0.001] | 0.040 [-0.100, 0.180] | 0.047 [-0.086, 0.182] |
| SF u2 ungated | 0.040 [-0.040, 0.120] | -0.180 [-0.320, -0.040] | -0.128 [-0.279, 0.018] | 0.060 [-0.060, 0.200] | 0.075 [-0.058, 0.211] |
| SF u4 ungated | 0.040 [-0.060, 0.140] | -0.180 [-0.340, -0.020] | -0.134 [-0.286, 0.018] | 0.060 [-0.080, 0.200] | 0.070 [-0.067, 0.208] |

| Readout | Wave 1 readers | Wave 2 readers | Wave 3 readers | Wave 4 readers | Credited chain first/middle/last | None precision | None precision first/middle/last | Supporting readers in none first/middle/last |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| D0 (a) | 16.000 | 2.480 | 0.000 | 0.000 | 3/3 · 1/1 · 8/8 | 91/95 | 91/95 · 18/18 · 95/95 | 4/50 · 0/33 · 0/50 |
| D0 (b) | 16.000 | 5.200 | 0.600 | 0.040 | 7/7 · 3/4 · 23/23 | 223/230 | 224/230 · 65/66 · 230/230 | 6/50 · 1/33 · 0/50 |
| D0 (c) | 16.000 | 3.520 | 1.280 | 0.640 | 6/6 · 3/4 · 18/18 | 207/216 | 209/216 · 81/83 · 216/216 | 7/50 · 2/33 · 0/50 |
| O u2 ungated | 16.000 | 3.280 | 0.160 | 0.000 | 6/6 · 3/6 · 20/20 | 214/225 | 216/225 · 105/107 · 225/225 | 9/50 · 2/33 · 0/50 |
| O u2 gated | 16.000 | 3.220 | 0.040 | 0.000 | 6/6 · 3/6 · 21/21 | 225/237 | 227/237 · 105/107 · 237/237 | 10/50 · 2/33 · 0/50 |
| O u4 ungated | 16.000 | 2.840 | 0.340 | 0.000 | 7/8 · 2/5 · 19/19 | 220/232 | 223/232 · 84/87 · 232/232 | 9/50 · 3/33 · 0/50 |
| O u4 gated | 16.000 | 2.900 | 0.320 | 0.000 | 7/8 · 2/5 · 19/19 | 220/232 | 223/232 · 84/87 · 232/232 | 9/50 · 3/33 · 0/50 |
| OA u2 ungated | 16.000 | 2.640 | 0.020 | 0.000 | 6/6 · 3/6 · 23/23 | 267/279 | 269/279 · 105/107 · 279/279 | 10/50 · 2/33 · 0/50 |
| OA u2 gated | 16.000 | 2.640 | 0.100 | 0.000 | 6/6 · 3/6 · 23/23 | 267/279 | 269/279 · 105/107 · 279/279 | 10/50 · 2/33 · 0/50 |
| OA u4 ungated | 16.000 | 3.020 | 0.560 | 0.020 | 6/6 · 2/5 · 21/21 | 229/240 | 231/240 · 92/94 · 240/240 | 9/50 · 2/33 · 0/50 |
| OA u4 gated | 16.000 | 3.000 | 0.600 | 0.020 | 6/6 · 1/4 · 20/20 | 226/239 | 229/239 · 93/96 · 239/239 | 10/50 · 3/33 · 0/50 |
| GT u2 ungated | 16.000 | 2.800 | 0.000 | 0.000 | 5/5 · 1/1 · 10/11 | 141/146 | 141/146 · 22/22 · 146/146 | 5/50 · 0/33 · 0/50 |
| GT u4 ungated | 16.000 | 3.120 | 0.440 | 0.300 | 5/5 · 2/2 · 11/12 | 156/161 | 156/161 · 30/30 · 161/161 | 5/50 · 0/33 · 0/50 |
| MC u2 ungated | 16.000 | 4.800 | 0.120 | 0.000 | 7/7 · 3/3 · 12/12 | 164/170 | 164/170 · 37/37 · 170/170 | 6/50 · 0/33 · 0/50 |
| MC u4 ungated | 16.000 | 6.140 | 0.460 | 0.220 | 6/6 · 3/3 · 13/13 | 165/170 | 166/170 · 45/46 · 170/170 | 4/50 · 1/33 · 0/50 |
| MX u2 ungated | 16.000 | 2.600 | 0.200 | 0.000 | 4/4 · 1/1 · 8/8 | 123/130 | 124/130 · 24/25 · 130/130 | 6/50 · 1/33 · 0/50 |
| MX u4 ungated | 16.000 | 2.900 | 0.000 | 0.000 | 4/4 · 1/1 · 9/9 | 144/151 | 144/151 · 34/34 · 151/151 | 7/50 · 0/33 · 0/50 |
| SF u2 ungated | 16.000 | 2.740 | 0.040 | 0.000 | 5/5 · 1/1 · 9/9 | 136/142 | 136/142 · 23/23 · 142/142 | 6/50 · 0/33 · 0/50 |
| SF u4 ungated | 16.000 | 3.000 | 0.080 | 0.000 | 4/4 · 1/2 · 9/10 | 136/143 | 136/143 · 38/38 · 143/143 | 7/50 · 0/33 · 0/50 |

| A42 comparison | Reader requests | Tokens | Mean absolute difference | P99 | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base vs serving adapter | 64 | 600 | 0.000000 | 0.000000 | 0.000000 |
| Serving adapter vs replay | 64 | 600 | 0.103710 | 2.518026 | 3.346318 |
| Base vs replay | 64 | 600 | 0.103710 | 2.518026 | 3.346318 |
| Base vs corrected serving adapter | 64 | 600 | 0.103712 | 2.508267 | 3.399101 |
| Corrected serving adapter vs replay | 64 | 600 | 0.007176 | 0.118328 | 0.231031 |

The original serving adapter populated 0 modules with nonzero weights.
The corrected export populated 80 modules with nonzero weights.

Padding uses left replay. The mean, p99 and maximum absolute differences are 0.014453, 0.151609 and 0.203400 nats/token.

The critic uses all fixed labels. The previous filter is evaluated on the same outputs. Brier scores come from held-out tasks.

| Arm | Update | Tasks | Fixed labels | Excluded under the previous filter | Held-out Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| O | 0 | 128 | 2479 | 2002 | 0.050 |
| O | 4 | 192 | 4542 | 3461 | 0.099 |
| OA | 0 | 128 | 2479 | 2002 | 0.050 |
| OA | 4 | 192 | 4466 | 3395 | 0.099 |

The step counts show how many scheduled optimizer steps received training actions. AdamW still advances with a zero gradient on an empty step.

| Arm | Update | Steps with actions / total | Sampling s | Old replay s | Steps s | Eval s | vLLM/replay mean | P99 | Maximum | Policy change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O | 1 | 8/8 | 49.761 | 283.135 | 411.845 | — | 0.014 | 0.195 | 0.525 | — |
| O | 2 | 8/8 | 58.419 | 299.764 | 409.907 | 226.345 | 0.015 | 0.186 | 1.541 | 0.204 |
| O | 3 | 8/8 | 54.964 | 302.744 | 439.245 | — | 0.013 | 0.173 | 0.548 | — |
| O | 4 | 8/8 | 49.666 | 259.682 | 397.720 | 186.604 | 0.010 | 0.166 | 0.439 | 0.491 |
| OA | 1 | 8/8 | 55.434 | 350.347 | 421.335 | — | 0.013 | 0.194 | 0.534 | — |
| OA | 2 | 8/8 | 64.555 | 359.711 | 417.341 | 189.645 | 0.013 | 0.178 | 0.874 | 0.228 |
| OA | 3 | 8/8 | 58.378 | 329.501 | 408.290 | — | 0.010 | 0.168 | 0.643 | — |
| OA | 4 | 8/8 | 56.872 | 317.694 | 397.356 | 194.968 | 0.008 | 0.161 | 0.605 | 0.462 |
| GT | 1 | 4/8 | 45.267 | 51.424 | 75.629 | — | 0.014 | 0.211 | 0.710 | — |
| GT | 2 | 8/8 | 54.325 | 54.406 | 160.351 | 100.969 | 0.012 | 0.176 | 0.413 | 0.081 |
| GT | 3 | 8/8 | 61.161 | 65.429 | 310.219 | — | 0.014 | 0.189 | 0.483 | — |
| GT | 4 | 6/8 | 58.224 | 65.671 | 229.926 | 106.216 | 0.012 | 0.170 | 0.698 | 0.105 |
| MC | 1 | 8/8 | 44.741 | 51.717 | 337.962 | — | 0.015 | 0.214 | 0.791 | — |
| MC | 2 | 8/8 | 63.553 | 67.507 | 444.698 | 124.959 | 0.012 | 0.181 | 0.975 | 0.402 |
| MC | 3 | 8/8 | 77.891 | 100.416 | 667.384 | — | 0.010 | 0.165 | 0.884 | — |
| MC | 4 | 8/8 | 75.163 | 103.118 | 686.947 | 138.746 | 0.008 | 0.162 | 0.604 | 0.878 |
| MX | 1 | 6/8 | 45.066 | 51.637 | 136.545 | — | 0.014 | 0.210 | 0.791 | — |
| MX | 2 | 8/8 | 52.759 | 51.970 | 87.568 | 103.491 | 0.014 | 0.179 | 0.569 | 0.048 |
| MX | 3 | 6/8 | 58.578 | 61.874 | 169.088 | — | 0.015 | 0.187 | 0.569 | — |
| MX | 4 | 6/8 | 54.338 | 59.422 | 136.406 | 104.385 | 0.011 | 0.175 | 0.643 | 0.106 |
| SF | 1 | 6/8 | 44.946 | 51.667 | 136.630 | — | 0.015 | 0.223 | 0.710 | — |
| SF | 2 | 8/8 | 53.164 | 53.100 | 101.670 | 103.475 | 0.014 | 0.178 | 0.522 | 0.051 |
| SF | 3 | 8/8 | 59.745 | 65.208 | 207.275 | — | 0.014 | 0.194 | 0.663 | — |
| SF | 4 | 8/8 | 55.747 | 59.447 | 120.022 | 107.666 | 0.012 | 0.211 | 0.705 | 0.085 |
| 1A | 1 | 8/8 | 123.085 | 23.580 | 63.873 | — | 0.011 | 0.167 | 0.686 | — |
| 1A | 2 | 8/8 | 139.683 | 24.371 | 57.356 | 819.317 | 0.012 | 0.164 | 0.812 | 0.023 |
| 1A | 3 | 4/8 | 178.399 | 26.937 | 50.107 | — | 0.011 | 0.166 | 0.625 | — |
| 1A | 4 | 2/8 | 141.562 | 33.881 | 18.096 | 480.905 | 0.010 | 0.163 | 0.408 | 0.033 |

| A3″ probe | Update | Last hop unassisted | Last hop injected | Paired change | Skipped | GPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| O | 2 | 10/36 | 12/36 | 0.056 [-0.053, 0.167] | 14 | 36.896 |
| O | 4 | 10/36 | 14/36 | 0.111 [0.000, 0.243] | 14 | 34.844 |
| OA | 2 | 10/36 | 10/36 | 0.000 [-0.138, 0.135] | 14 | 36.147 |
| OA | 4 | 11/36 | 15/36 | 0.111 [0.000, 0.243] | 14 | 36.225 |

A47 keeps malformed samples at zero reward. `MORE` is valid only before the final call. Answerer advantages use the kept group mean and the role's positive reward mass across the update.

| OA update | Training answerer calls/task | Samples kept | Positive reward mass | Malformed samples | Mean absolute advantage | Answerer replay mean | P99 | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.047 | 268/268 | 94.000 | 0 | 0.030 | 0.007 | 0.178 | 0.512 |
| 2 | 1.016 | 258/260 | 94.000 | 0 | 0.043 | 0.007 | 0.172 | 0.874 |
| 3 | 1.062 | 272/272 | 110.000 | 0 | 0.026 | 0.005 | 0.147 | 0.406 |
| 4 | 1.047 | 268/268 | 124.000 | 1 | 0.052 | 0.004 | 0.110 | 0.605 |

| OA readout | Misses naming an earlier hop | Misses naming no board value | Misses naming another board value |
| --- | ---: | ---: | ---: |
| D0 (a) | 3/3 | 0/3 | 0/3 |
| OA u2 ungated | 2/5 | 1/5 | 2/5 |
| OA u2 gated | 1/5 | 1/5 | 3/5 |
| OA u4 ungated | 1/5 | 4/5 | 0/5 |
| OA u4 gated | 1/5 | 4/5 | 0/5 |

**D-1 passed.**
Paired EM difference +0.000 (95% CI -0.060 to +0.060).

**D-2 failed.**

**D-3 passed.**
Paired EM difference +0.180 (95% CI +0.040 to +0.320).
Paired EM difference +0.080 (95% CI -0.040 to +0.200).

**D-4 failed.**

O project targets accuracy not met, speed met.

**E-1 passed.**

**E-2 passed.**
Paired EM difference +0.020 (95% CI -0.080 to +0.120).

**E-3 passed.**

OA project targets accuracy not met, speed met.

## gemma4_12b

GPU lock time is 6,869 of 28,800 seconds.

Gemma D0 (a) served with a 24,576-token context and a GPU memory fraction of 0.45. The D1 readouts use a 16,384-token context and a fraction of 0.40 to leave room for eager replay. The historical task times reflect these allocations.

| Readout | EM | F1 | Mean task s | Last hop | EM with last hop | EM without last hop | Relay fill | Answerer calls | Posted cards | Prompt | Cached | Completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 (a) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.929 | 0/50 | 0/0 | 0/50 | 0/50 | 1.000 | 0.000 | 4389.940 | 94.720 | 54.880 |
| O u2 ungated | 0.080 [0.020, 0.160] | 0.128 [0.051, 0.219] | 1.207 | 4/50 | 3/4 | 1/46 | 0/46 | 1.040 | 0.860 | 4852.340 | 184.320 | 61.820 |
| O u2 gated | 0.060 [0.000, 0.140] | 0.108 [0.036, 0.193] | 1.211 | 2/50 | 2/2 | 1/48 | 0/48 | 1.060 | 0.660 | 4828.560 | 181.760 | 62.440 |
| O u4 ungated | 0.100 [0.020, 0.180] | 0.140 [0.056, 0.238] | 1.183 | 12/50 | 5/12 | 0/38 | 3/41 | 1.000 | 1.820 | 5040.860 | 275.200 | 61.380 |
| O u4 gated | 0.120 [0.040, 0.220] | 0.160 [0.068, 0.262] | 1.188 | 11/50 | 5/11 | 1/39 | 4/43 | 1.000 | 1.660 | 5020.000 | 266.240 | 62.020 |
| GT u2 ungated | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.056 | 0/50 | 0/0 | 0/50 | 0/50 | 1.000 | 0.000 | 4389.940 | 93.440 | 54.880 |
| GT u4 ungated | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.061 | 0/50 | 0/0 | 0/50 | 0/50 | 1.000 | 0.000 | 4389.940 | 93.440 | 54.880 |
| SF u2 ungated | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.074 | 0/50 | 0/0 | 0/50 | 0/50 | 1.000 | 0.000 | 4389.940 | 93.440 | 55.760 |
| SF u4 ungated | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.063 | 0/50 | 0/0 | 0/50 | 0/50 | 1.000 | 0.020 | 4390.660 | 93.440 | 55.060 |

Shared update 0 is D0 (a) at 0.000 EM.

The frozen one-agent default scored 0.520 EM at 9.467 mean seconds over 50 tasks. The 1A updates are reused from Amendment 12 where available.

Gemma D0 (b) and (c) are unavailable because Amendment 12 did not train a Gemma O adapter (A44).

Arms with four completed updates and both evaluations are O, GT, SF.

| Readout | Tasks | Hop facts among posted cards | Last hop after wave 1 | Mean reader waves | Median task s | Evaluation GPU s | Reader cap cuts | Answerer cap cuts | Unparsable answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 (a) | 50 | 0/0 (—) | 0/50 (0.000) | 1.000 | 0.905 | 46.479 | 2/800 (0.003) | 49/50 (0.980) | 50/50 (1.000) |
| O u2 ungated | 50 | 10/43 (0.233) | 4/50 (0.080) | 1.300 | 1.073 | 60.361 | 6/855 (0.007) | 37/52 (0.712) | 37/50 (0.740) |
| O u2 gated | 50 | 6/33 (0.182) | 2/50 (0.040) | 1.300 | 1.054 | 60.574 | 5/855 (0.006) | 37/53 (0.698) | 38/50 (0.760) |
| O u4 ungated | 50 | 26/91 (0.286) | 9/50 (0.180) | 1.360 | 1.120 | 59.197 | 2/854 (0.002) | 33/50 (0.660) | 33/50 (0.660) |
| O u4 gated | 50 | 23/83 (0.277) | 7/50 (0.140) | 1.360 | 1.082 | 59.440 | 2/854 (0.002) | 31/50 (0.620) | 32/50 (0.640) |
| GT u2 ungated | 50 | 0/0 (—) | 0/50 (0.000) | 1.000 | 1.039 | 52.839 | 2/800 (0.003) | 49/50 (0.980) | 50/50 (1.000) |
| GT u4 ungated | 50 | 0/0 (—) | 0/50 (0.000) | 1.000 | 1.043 | 53.082 | 2/800 (0.003) | 49/50 (0.980) | 50/50 (1.000) |
| SF u2 ungated | 50 | 0/0 (—) | 0/50 (0.000) | 1.000 | 1.032 | 53.714 | 1/800 (0.001) | 49/50 (0.980) | 50/50 (1.000) |
| SF u4 ungated | 50 | 0/1 (0.000) | 0/50 (0.000) | 1.000 | 1.023 | 53.182 | 1/800 (0.001) | 48/50 (0.960) | 49/50 (0.980) |

| Readout | ΔEM vs D0 (a) | ΔEM vs one-agent default | ΔF1 vs one-agent default | ΔEM vs I7 | ΔF1 vs I7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| O u2 ungated | 0.080 [0.020, 0.160] | -0.440 [-0.600, -0.280] | -0.563 [-0.697, -0.425] | -0.160 [-0.300, -0.040] | -0.182 [-0.318, -0.049] |
| O u2 gated | 0.060 [0.000, 0.140] | -0.460 [-0.600, -0.320] | -0.583 [-0.715, -0.446] | -0.180 [-0.300, -0.060] | -0.202 [-0.330, -0.080] |
| O u4 ungated | 0.100 [0.020, 0.180] | -0.420 [-0.580, -0.260] | -0.551 [-0.685, -0.416] | -0.140 [-0.280, 0.000] | -0.170 [-0.311, -0.030] |
| O u4 gated | 0.120 [0.040, 0.220] | -0.400 [-0.540, -0.260] | -0.531 [-0.663, -0.401] | -0.120 [-0.260, 0.000] | -0.150 [-0.287, -0.018] |
| GT u2 ungated | 0.000 [0.000, 0.000] | -0.520 [-0.660, -0.380] | -0.691 [-0.800, -0.577] | -0.240 [-0.360, -0.120] | -0.310 [-0.435, -0.190] |
| GT u4 ungated | 0.000 [0.000, 0.000] | -0.520 [-0.660, -0.380] | -0.691 [-0.800, -0.577] | -0.240 [-0.360, -0.120] | -0.310 [-0.435, -0.190] |
| SF u2 ungated | 0.000 [0.000, 0.000] | -0.520 [-0.660, -0.380] | -0.691 [-0.800, -0.577] | -0.240 [-0.360, -0.120] | -0.310 [-0.435, -0.190] |
| SF u4 ungated | 0.000 [0.000, 0.000] | -0.520 [-0.660, -0.380] | -0.691 [-0.800, -0.577] | -0.240 [-0.360, -0.120] | -0.310 [-0.435, -0.190] |

| Readout | Wave 1 readers | Wave 2 readers | Wave 3 readers | Wave 4 readers | Credited chain first/middle/last | None precision | None precision first/middle/last | Supporting readers in none first/middle/last |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| D0 (a) | 16.000 | 0.000 | 0.000 | 0.000 | 0/0 · 0/0 · 0/0 | 0/0 | 0/0 · 0/0 · 0/0 | 0/50 · 0/33 · 0/50 |
| O u2 ungated | 16.000 | 0.700 | 0.200 | 0.200 | 0/0 · 0/0 · 2/2 | 32/33 | 32/33 · 0/0 · 33/33 | 1/50 · 0/33 · 0/50 |
| O u2 gated | 16.000 | 0.680 | 0.220 | 0.200 | 0/0 · 0/0 · 2/2 | 32/33 | 32/33 · 0/0 · 33/33 | 1/50 · 0/33 · 0/50 |
| O u4 ungated | 16.000 | 1.080 | 0.000 | 0.000 | 0/0 · 0/1 · 9/9 | 95/99 | 96/99 · 40/41 · 99/99 | 3/50 · 1/33 · 0/50 |
| O u4 gated | 16.000 | 1.080 | 0.000 | 0.000 | 0/0 · 0/1 · 8/8 | 101/106 | 102/106 · 40/41 · 106/106 | 4/50 · 1/33 · 0/50 |
| GT u2 ungated | 16.000 | 0.000 | 0.000 | 0.000 | 0/0 · 0/0 · 0/0 | 0/0 | 0/0 · 0/0 · 0/0 | 0/50 · 0/33 · 0/50 |
| GT u4 ungated | 16.000 | 0.000 | 0.000 | 0.000 | 0/0 · 0/0 · 0/0 | 0/0 | 0/0 · 0/0 · 0/0 | 0/50 · 0/33 · 0/50 |
| SF u2 ungated | 16.000 | 0.000 | 0.000 | 0.000 | 0/0 · 0/0 · 0/0 | 0/0 | 0/0 · 0/0 · 0/0 | 0/50 · 0/33 · 0/50 |
| SF u4 ungated | 16.000 | 0.000 | 0.000 | 0.000 | 0/0 · 0/0 · 0/0 | 0/0 | 0/0 · 0/0 · 0/0 | 0/50 · 0/33 · 0/50 |

The A42 check uses a synthetic nonzero adapter because Gemma has no Amendment 12 O checkpoint.

| A42 comparison | Reader requests | Tokens | Mean absolute difference | P99 | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base vs serving adapter | 64 | 150 | 0.009599 | 0.284401 | 0.299920 |
| Serving adapter vs replay | 64 | 150 | 0.007747 | 0.236795 | 0.302692 |
| Base vs replay | 64 | 150 | 0.013560 | 0.385309 | 0.581616 |

The original serving adapter populated 192 modules with nonzero weights.

Padding uses left replay. The mean, p99 and maximum absolute differences are 0.002000, 0.057549 and 0.078480 nats/token.

The critic uses all fixed labels. The previous filter is evaluated on the same outputs. Brier scores come from held-out tasks.

| Arm | Update | Tasks | Fixed labels | Excluded under the previous filter | Held-out Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| O | 0 | 128 | 278 | 59 | 0.125 |
| O | 4 | 192 | 925 | 262 | 0.191 |

The step counts show how many scheduled optimizer steps received training actions. AdamW still advances with a zero gradient on an empty step.

| Arm | Update | Steps with actions / total | Sampling s | Old replay s | Steps s | Eval s | vLLM/replay mean | P99 | Maximum | Policy change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O | 1 | 8/8 | 41.636 | 327.837 | 469.007 | — | 0.011 | 0.281 | 1.751 | — |
| O | 2 | 8/8 | 51.717 | 383.546 | 558.322 | 257.636 | 0.016 | 0.411 | 4.155 | 0.135 |
| O | 3 | 8/8 | 55.351 | 401.688 | 514.971 | — | 0.014 | 0.309 | 1.203 | — |
| O | 4 | 8/8 | 58.442 | 433.751 | 690.645 | 221.113 | 0.020 | 0.350 | 4.078 | 0.206 |
| GT | 1 | 0/8 | 20.472 | 65.840 | 0.367 | — | 0.005 | 0.121 | 0.897 | — |
| GT | 2 | 0/8 | 24.377 | 69.876 | 0.150 | 105.492 | 0.008 | 0.234 | 0.752 | 0.000 |
| GT | 3 | 0/8 | 26.007 | 68.221 | 0.160 | — | 0.011 | 0.308 | 2.118 | — |
| GT | 4 | 0/8 | 24.389 | 66.205 | 0.153 | 106.040 | 0.014 | 0.403 | 1.671 | 0.000 |
| SF | 1 | 2/8 | 20.066 | 65.804 | 33.364 | — | 0.005 | 0.121 | 0.898 | — |
| SF | 2 | 0/8 | 25.461 | 70.441 | 0.149 | 107.258 | 0.010 | 0.319 | 0.813 | 0.049 |
| SF | 3 | 0/8 | 26.102 | 69.037 | 0.154 | — | 0.011 | 0.329 | 1.355 | — |
| SF | 4 | 0/8 | 25.678 | 66.993 | 0.147 | 106.775 | 0.014 | 0.346 | 2.098 | 0.070 |

| A3″ probe | Update | Last hop unassisted | Last hop injected | Paired change | Skipped | GPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| O | 2 | 1/36 | 11/36 | 0.278 [0.135, 0.429] | 14 | 42.387 |
| O | 4 | 5/36 | 15/36 | 0.278 [0.111, 0.444] | 14 | 44.497 |

**D-2 failed.**

**D-3 failed.**
Paired EM difference +0.100 (95% CI +0.020 to +0.180).

**D-4 passed.**

O project targets accuracy not met, speed met.

## Amendment 15

Qwen3.5-9B used 4,897 of 14,400 charged GPU-lock seconds.

Across 64 saved D1 OA update-4 training rollouts, C1 excludes 651 of 1,168 reader actions from the update baseline and loss. Of those, 636 previously received critic fill and 15 retain fixed zero labels for critic fitting. R1 would mark 54 outputs on the observed boards before each wave.

| Readout | EM | F1 | Mean task s | Last hop | EM with last hop | EM without last hop | Relay fill | Answerer calls | Posted cards | Prompt | Cached | Completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0′ (a′) | 0.340 [0.220, 0.480] | 0.425 [0.300, 0.556] | 1.080 | 11/50 | 11/11 | 6/39 | 3/42 | 1.000 | 4.840 | 6381.920 | 242.880 | 127.300 |
| D0′ (b′) | 0.500 [0.360, 0.640] | 0.533 [0.399, 0.665] | 1.170 | 23/50 | 19/23 | 6/27 | 4/31 | 1.060 | 5.140 | 6993.640 | 475.200 | 94.720 |
| P u4 ungated | 0.460 [0.320, 0.600] | 0.516 [0.384, 0.646] | 1.173 | 22/50 | 19/22 | 4/28 | 4/32 | 1.080 | 6.340 | 7496.460 | 876.480 | 93.460 |
| P u4 gated | 0.460 [0.320, 0.600] | 0.523 [0.390, 0.655] | 1.188 | 22/50 | 19/22 | 4/28 | 4/32 | 1.080 | 6.280 | 7574.940 | 939.840 | 94.040 |
| P u8 ungated | 0.480 [0.340, 0.620] | 0.548 [0.415, 0.682] | 1.025 | 27/50 | 23/27 | 1/23 | 3/26 | 1.060 | 4.420 | 6054.300 | 190.080 | 75.800 |
| P u8 gated | 0.480 [0.340, 0.620] | 0.548 [0.415, 0.682] | 1.029 | 27/50 | 23/27 | 1/23 | 3/26 | 1.060 | 4.460 | 6059.960 | 190.080 | 77.100 |

| Readout | Reader cap cuts | Answerer cap cuts | Unparsable answers |
| --- | ---: | ---: | ---: |
| D0′ (a′) | 43/924 (0.047) | 1/50 (0.020) | 0/50 (0.000) |
| D0′ (b′) | 14/953 (0.015) | 1/53 (0.019) | 0/50 (0.000) |
| P u4 ungated | 4/962 (0.004) | 1/54 (0.019) | 0/50 (0.000) |
| P u4 gated | 6/963 (0.006) | 2/54 (0.037) | 0/50 (0.000) |
| P u8 ungated | 3/892 (0.003) | 2/53 (0.038) | 0/50 (0.000) |
| P u8 gated | 4/892 (0.004) | 2/53 (0.038) | 0/50 (0.000) |

| Readout | First-hop holder NONE at wave 1 | First-hop fact after wave 1 | Last-hop holder woken | Woken holder wrote the last-hop value | Relay fill |
| --- | ---: | ---: | ---: | ---: | ---: |
| D1 OA u4 ungated | 19/50 | 18/50 | 14/31 | 4/14 | 4/31 |
| D0′ (a′) | 8/50 | 23/50 | 20/42 | 7/20 | 3/42 |
| D0′ (b′) | 19/50 | 18/50 | 13/31 | 6/13 | 4/31 |
| P u4 ungated | 18/50 | 17/50 | 14/32 | 6/14 | 4/32 |
| P u4 gated | 17/50 | 17/50 | 14/32 | 5/14 | 4/32 |
| P u8 ungated | 30/50 | 5/50 | 9/26 | 4/9 | 3/26 |
| P u8 gated | 29/50 | 5/50 | 9/26 | 4/9 | 3/26 |

The woken and relay-fill denominators are tasks missing the last hop after wave 1.
Holder correctness uses the woken tasks.

The saved D1 OA reads contain 19/50 exact NONE outputs by the wave-1 first-hop holders. The amendment cites 20/50. F-1 retains its registered threshold of 12/50.

| Injection probe | Unassisted last-hop posts | Injected last-hop posts | Paired difference [95% CI] | Skipped |
| --- | ---: | ---: | ---: | ---: |
| D0′ (a′) | 6/36 | 15/36 | 0.250 [0.111, 0.400] | 14 |
| D0′ (b′) | 11/36 | 17/36 | 0.167 [0.000, 0.333] | 14 |
| P u4 ungated | 10/36 | 20/36 | 0.278 [0.139, 0.429] | 14 |
| P u8 ungated | 15/36 | 18/36 | 0.083 [-0.056, 0.229] | 14 |

| P update | Reader positive masses | Undetermined actions excluded | Fixed zero labels in undetermined role | Duplicate values | Triggered readers and output checks | Answerer kept / drawn | Answerer positive mass | Malformed answerer samples |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | last 14.000, bridge 8.000, none 55.000 | 963 | 89 | 54 | 235 (duplicate_value 54, format 22, none 49, posted 48, sentence_not_located 55, value_equals_key 7) | 256/256 | 91.000 | 0 |
| 2 | last 21.000, bridge 14.000, none 72.000 | 913 | 79 | 80 | 268 (duplicate_value 80, format 3, none 49, posted 84, sentence_not_located 38, value_equals_key 14) | 257/264 | 110.000 | 0 |
| 3 | last 30.000, bridge 9.000, none 176.000 | 703 | 57 | 71 | 254 (duplicate_value 69, none 53, posted 88, sentence_not_located 38, value_equals_key 6) | 264/268 | 124.000 | 0 |
| 4 | last 35.000, bridge 7.000, none 222.000 | 729 | 43 | 64 | 230 (duplicate_value 62, format 1, none 54, posted 88, sentence_not_located 18, value_equals_key 7) | 284/288 | 114.000 | 0 |
| 5 | last 33.000, bridge 11.000, none 280.000 | 697 | 36 | 40 | 214 (duplicate_pair 1, duplicate_value 40, format 1, none 73, posted 71, sentence_not_located 23, value_equals_key 5) | 281/284 | 115.000 | 0 |
| 6 | last 33.000, bridge 11.000, none 296.000 | 667 | 52 | 49 | 170 (duplicate_value 48, format 1, none 41, posted 52, sentence_not_located 25, value_equals_key 3) | 271/272 | 135.000 | 0 |
| 7 | last 28.000, bridge 1.000, none 281.000 | 677 | 37 | 42 | 157 (duplicate_value 42, format 3, none 43, posted 51, sentence_not_located 18) | 263/268 | 110.000 | 0 |
| 8 | last 37.000, bridge 5.000, none 358.000 | 597 | 35 | 38 | 134 (duplicate_value 37, format 3, none 40, posted 36, sentence_not_located 16, value_equals_key 2) | 258/260 | 125.000 | 0 |

At update 4, the gated critic used 4494 fixed labels. The prior independence filter would exclude 3404. Task-held-out Brier score was 0.082.
At update 8, the gated critic used 6772 fixed labels. The prior independence filter would exclude 5192. Task-held-out Brier score was 0.099.

**F-1 failed.**

**F-2 passed.**

**F-3 failed.**

**F-4 passed.**
Paired EM difference versus D1 OA update 4 was +0.040 (95% CI -0.080 to +0.160).

Project targets at P update 8 were EM not met, time met.

## Amendment 16 — Branch replay reader credit

Arm B used 4,278 of 14,400 GPU-lock seconds across completed holds. Its I8⁗ readouts use the shared answerer adapter.

In the P training records, all 3,084 posted outputs started with VALUE token `23087`. Checks rejected 1,856 outputs that started with VALUE and all 4,871 outputs with other starts.

The CPU inventory uses the first eight saved P update-8 training rollouts. Under A53, only outputs with another start get a forced VALUE sample. A forced sample triggers a replay when it passes the card checks. Each replay uses the recorded prefix and rechecks the other reader outputs in the edited wave.

| Training rollout | Removal replays | Forced sample candidates | Maximum replays |
| --- | ---: | ---: | ---: |
| musique:3hop1__783119_291186_4303 | 4 | 12 | 16 |
| musique:2hop__145056_686699 | 5 | 15 | 20 |
| musique:3hop1__91116_594903_41375 | 6 | 9 | 15 |
| musique:2hop__784279_47779 | 3 | 13 | 16 |
| musique:2hop__577068_5348 | 4 | 12 | 16 |
| musique:2hop__600780_90697 | 0 | 14 | 14 |
| musique:2hop__828334_378383 | 6 | 11 | 17 |
| musique:2hop__79765_89294 | 1 | 14 | 15 |

The first GPU check used eight saved ungated P update-8 development rollouts. Final boards matched in 2/8, all wave boards matched in 2/8, and answers matched in 5/8.

| Readout | EM | F1 | Mean task s | Last hop | EM with last hop | EM without last hop | Relay fill | Answerer calls | Posted cards | Prompt | Cached | Completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B u4 ungated | 0.360 [0.240, 0.500] | 0.450 [0.323, 0.582] | 1.421 | 19/50 | 14/19 | 4/31 | 9/40 | 1.000 | 6.080 | 7369.460 | 570.240 | 146.860 |
| B u8 ungated | 0.420 [0.280, 0.560] | 0.517 [0.388, 0.648] | 1.478 | 24/50 | 16/24 | 5/26 | 5/31 | 1.000 | 6.880 | 7688.480 | 939.840 | 147.880 |

| Readout | Reader cap cuts | Answerer cap cuts | Unparsable answers |
| --- | ---: | ---: | ---: |
| B u4 ungated | 50/982 (0.051) | 2/50 (0.040) | 0/50 (0.000) |
| B u8 ungated | 45/983 (0.046) | 3/50 (0.060) | 1/50 (0.020) |

| Readout | First-hop holder NONE at wave 1 | First-hop fact after wave 1 | Last-hop holder woken | Woken holder wrote the last-hop value | Relay fill |
| --- | ---: | ---: | ---: | ---: | ---: |
| B u4 ungated | 2/50 | 27/50 | 25/40 | 11/25 | 9/40 |
| B u8 ungated | 0/50 | 31/50 | 21/31 | 7/21 | 5/31 |

| Injection probe | Unassisted last-hop posts | Injected last-hop posts | Paired difference [95% CI] | Skipped |
| --- | ---: | ---: | ---: | ---: |
| B u4 ungated | 8/36 | 22/36 | 0.389 [0.194, 0.579] | 14 |
| B u8 ungated | 14/36 | 23/36 | 0.250 [0.088, 0.417] | 14 |

| B update | Outputs replayed / drawn | Replay GPU s | Forced sample GPU s | Wave-1 first-token advantage, supporting / other | Wave-1 NONE, supporting / other | Answerer kept / drawn | Answerer positive mass | Malformed answerer samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 399/1249 | 128.175 | 12.881 | 0.00159 / 0.000606 | 5.4% / 32.2% | 272/272 | 98.000 | 0 |
| 2 | 508/1311 | 201.255 | 8.973 | -0.0122 / -0.00247 | 3.4% / 10.7% | 264/264 | 89.000 | 0 |
| 3 | 433/1282 | 159.044 | 5.443 | 0.00521 / -0.000532 | 1.4% / 4.7% | 256/256 | 97.000 | 0 |
| 4 | 356/1212 | 115.093 | 3.559 | 0.000431 / 0.000759 | 0.7% / 3.8% | 263/264 | 111.000 | 0 |
| 5 | 474/1330 | 201.610 | 6.708 | 0.000305 / 0.000363 | 1.4% / 6.5% | 256/256 | 99.000 | 0 |
| 6 | 438/1299 | 180.136 | 6.502 | -0.00461 / -0.00563 | 2.8% / 10.6% | 254/260 | 102.000 | 0 |
| 7 | 385/1272 | 157.584 | 2.255 | 0.00234 / 0.000563 | 0.0% / 1.7% | 256/256 | 130.000 | 0 |
| 8 | 498/1324 | 201.871 | 0.163 | 0.00198 / -0.000626 | 0.0% / 0.1% | 255/256 | 113.000 | 0 |

| B update | Rejected VALUE starts skipped | Forced samples | Other edited-wave checks changed | Wave boards changed | Later reader outputs changed / added / removed | Later answerer outputs changed / added / removed | Final answers changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 557 | 348 | 7 | 1137 | 389 / 42 / 204 | 507 / 40 / 40 | 115 |
| 2 | 700 | 134 | 10 | 1416 | 508 / 22 / 195 | 622 / 24 / 28 | 148 |
| 3 | 803 | 57 | 6 | 1180 | 414 / 22 / 167 | 441 / 28 / 0 | 109 |
| 4 | 825 | 39 | 3 | 988 | 254 / 12 / 145 | 446 / 12 / 24 | 112 |
| 5 | 785 | 80 | 2 | 1322 | 516 / 7 / 194 | 560 / 8 / 0 | 120 |
| 6 | 763 | 111 | 2 | 1221 | 542 / 4 / 169 | 539 / 4 / 12 | 133 |
| 7 | 872 | 18 | 4 | 1073 | 350 / 11 / 152 | 465 / 36 / 0 | 107 |
| 8 | 825 | 1 | 5 | 1370 | 495 / 10 / 156 | 567 / 8 / 0 | 137 |

| B update-8 comparison | Paired EM difference [95% CI] |
| --- | ---: |
| D0′ (b′) | -0.080 [-0.200, 0.020] |
| P u8 ungated | -0.060 [-0.220, 0.100] |

G-1 passed, G-2 failed, G-3 failed, G-4 failed.
Project targets at B update 8 were EM not met, time met.

## Amendment 17 — Deterministic branch evaluator

Arm E used 1,206 of 14,400 GPU-lock seconds across completed holds.

The latest gate failed. On eight saved P update-8 development rollouts, 2/20 repeats differed by more than 0.01. The allowed share was 5%. The gate used 17.89 GPU seconds.

Removal effect is the factual score minus the score after removing a posted card.

| Reader’s share | Posted cards removed | Mean removal effect |
| --- | ---: | ---: |
| supporting | 13 | 0.211 |
| other | 17 | 0.002 |

| Gate configuration | Repeats above 0.01 | Result |
| --- | ---: | --- |
| Original | 0/20 | Passed |
| Bounded scoring batches | 1/20 | Passed |
| Bounded scoring batches with synchronous scheduling | 2/20 | Failed |

Arm E stopped after 1 completed update under the registered repeatability rule.

3 holds stopped during alias scoring with a CUDA illegal memory access. Recovery retained the completed update, saved rollout and completed branch shards.

| E update | Boards scored | Evaluator calls (alias calls) | Evaluator GPU s | First-token advantage mean / SD / zero share | Later-token advantage mean / SD / zero share | Wave-1 first-token advantage, supporting / other | Wave-1 NONE, supporting / other | Rejected VALUE starts | Answerer kept / drawn | Answerer positive mass | Malformed answerer samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 495 | 2649 (612) | 134.847 | 0.000563 / 0.00772 / 67.5% | 0.00662 / 0.0358 / 56.7% | 0.00151 / 0.000417 | 5.4% / 32.0% | 550 | 264/264 | 88.000 | 0 |

H-1 untested, H-2 untested, H-3 untested, H-4 untested.

## Amendment 18

Arm F used 1,036 of 14,400 GPU-lock seconds.

F3 repeated 20 factual wave boards from eight saved P update-8 development rollouts. Paired evaluator differences had SD 0.01091 over 8.06 GPU seconds. Compare this with the raw advantage SDs below.

F5 scored B update-8 final boards in 7.53 GPU seconds.

| Scoring model | Final card with last-hop text | Mean alias probability | Probability above 0.5 |
| --- | --- | ---: | ---: |
| Base | Present | 0.588 | 22/35 |
| Base | Absent | 0.013 | 0/15 |
| B update-8 adapter | Present | 0.613 | 21/35 |
| B update-8 adapter | Absent | 0.014 | 0/15 |

Training time is the mean latency from a task's first request to the executed answer. Amortized time divides collection wall time by the number of tasks. F4 uses the ungated evaluation mean at updates 4 and 8 (A56).

| Update | Evaluator calls (alias calls) | Evaluator GPU s | Reader 1st token mean / SD / zero share | Reader later tokens mean / SD / zero share | Answerer mean / SD / zero share | Answerer kept / drawn | Malformed | Mean task s | Amortized s/task | λ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2759 (612) | 145.338 | 0.00271 / 0.0353 / 67.9% | 0.0305 / 0.16 / 56.4% | 0 / 0.121 / 92.6% | 272/272 | 0 | 3.194 | 0.978 | 0 |

Gradient terms are L2 norms per optimizer step, after division by the shared rollout count and before summing and clipping.

| Update | Reader norms in step order | Answerer norms in step order |
| --- | --- | --- |
| 1 | 0.838, 2.21, 1.79, 2.7, 0.429, 1.04, 1.43, 1.87 | 2.47, 2.02, 1.04, 1.11, 0.0924, 9.07e-06, 0.0861, 0.0691 |

2 GPU hold(s) hit a CUDA illegal memory access.
Arm F stopped after one retry in a fresh process.

G-1 unmeasured, G-2 unmeasured, G-3 unmeasured.

## Amendment 20

Arm L used 1,983 of 14,400 GPU-lock seconds.

The exact answer sequences end with the model’s EOS token. Alias scores use the rollout adapter in a fresh eager vLLM process with prefix caching disabled. Training uses detached board and alias weights and one synchronized gradient step per update.

| Readout | EM | F1 | Mean task s | Last hop | EM with last hop | EM without last hop | Relay fill | Answerer calls | Posted cards | Prompt | Cached | Completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L u4 ungated | 0.320 [0.200, 0.460] | 0.418 [0.295, 0.545] | 1.657 | 10/50 | 7/10 | 9/40 | 3/43 | 1.000 | 5.860 | 7292.560 | 570.240 | 146.800 |

| Readout | First-hop holder NONE | First hop after wave 1 | Last-hop holder woken | Woken holder wrote last-hop value | Relay fill (ρ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| L u4 ungated | 3/50 | 24/50 | 23/43 | 5/23 | 3/43 |

L u4 ungated exceeded the 1.64 s/task limit.

| Injection probe | Unassisted | Injected | Paired difference [95% CI] | Skipped |
| --- | ---: | ---: | ---: | ---: |
| L u4 ungated | 5/36 | 17/36 | 0.333 [0.158, 0.513] | 14 |

| Update | ESS mean / SD / range | All-wrong groups ESS < 3.5 | Scoring GPU s | Scoring path (boards) | Mean rollout s/task | Amortized s/task | λ |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 2.664 / 1.082 / 1.000–4.000 | 8/8 | 49.046 | eager_vllm (64) | 3.055 | 0.844 | 0.0 |
| 2 | 2.818 / 0.968 / 1.196–4.000 | 7/8 | 65.385 | eager_vllm (64) | 4.372 | 1.214 | 0.0 |
| 3 | 2.577 / 1.166 / 1.000–4.000 | 8/8 | 51.130 | eager_vllm (64) | 4.238 | 1.175 | 0.0 |
| 4 | 2.084 / 1.113 / 1.000–4.000 | 6/6 | 54.316 | eager_vllm (64) | 4.288 | 1.159 | 0.0 |

| Update | EM | Mean log10 likelihood, none / some / all hops (n) |
| --- | --- | --- |
| 1 | wrong | -6.687 (11) / -7.173 (20) / -3.593 (8) |
| 1 | correct | — (0) / -0.027 (11) / -0.046 (14) |
| 2 | wrong | -4.030 (16) / -3.992 (15) / -0.913 (10) |
| 2 | correct | -0.182 (1) / -0.191 (13) / -0.012 (9) |
| 3 | wrong | -5.402 (18) / -5.857 (21) / — (0) |
| 3 | correct | -0.095 (4) / -0.092 (4) / -0.046 (17) |
| 4 | wrong | -5.733 (11) / -4.950 (22) / -2.362 (9) |
| 4 | correct | -0.035 (1) / -0.129 (7) / -0.285 (14) |

| Update | Reader mean / SD / range | Answerer decision mean / SD / range | Answer likelihood mean / SD / range |
| --- | ---: | ---: | ---: |
| 1 | 0.000 / 0.233 / -0.250–0.750 | -0.221 / 0.010 / -0.228–-0.207 | 0.250 / 0.235 / 0.000–1.000 |
| 2 | 0.006 / 0.216 / -0.250–0.661 | 0.661 / 0.000 / 0.661–0.661 | 0.250 / 0.204 / 0.000–0.911 |
| 3 | 0.000 / 0.249 / -0.250–0.750 | -0.062 / 0.171 / -0.233–0.109 | 0.250 / 0.255 / 0.000–1.000 |
| 4 | 0.002 / 0.314 / -0.250–0.750 | 0.350 / 0.000 / 0.350–0.350 | 0.250 / 0.309 / 0.000–1.000 |

M-1 update 1 passed, update 2 passed, update 3 passed, update 4 passed.
M-2 unmeasured, M-3 unmeasured.

## Amendment 21

### A. Decoding noise floor

17/20 original board positions produced no next-wave reader requests. The run used 46 supplemental positions from arm F.
Exact text matched in 100/100 request pairs. VALUE changed in 0/100. Prediction A **passed**.

| Board wave | Request pairs | Text changes | VALUE changes |
| ---: | ---: | ---: | ---: |
| 1 | 95 | 0.0% | 0.0% |
| 2 | 5 | 0.0% | 0.0% |

### B. Response function

Probe counts P1 133, P2 195, P3 75, P4 9. P3 used 21 fallback triggers.
The fixed batch has 1202 reader outputs and 322 card deletions. 14 distinct shared children survived in 30 deletion events.

| Estimator | Wave-1 VALUE | Woken VALUE | Exact | Sentence | Echo |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 | -0.316 | -0.007 | 0.001 | 0.022 | -0.014 |
| E2 | -0.650 | 0.042 | 0.008 | 0.011 | -0.034 |
| E3 | -0.256 | 0.257 | 0.006 | 0.055 | 0.043 |
| E4 | 0.320 | 0.015 | -0.003 | 0.083 | -0.032 |
| E5 | 0.326 | -0.001 | 0.000 | -0.003 | 0.002 |
| E6 | -0.130 | 0.034 | 0.002 | 0.100 | 0.024 |
| E7 | -0.086 | 0.030 | -0.006 | -0.039 | -0.014 |

Fitted slopes P1 VALUE − NONE -0.071, P2 VALUE − NONE 0.035, P3 exact − sentence -0.083, P3 exact − echo 0.592, P3 exact − NONE 10.278.
Sealed predictions SHA-256 `89e54de21c2ea26c61b41c618d2b66f35c615ef9ea32264b5b18dd47c09cde8a`. P4 is descriptive because the registration supplies no corresponding behaviour share.

| Estimator | Steps | Contrast | Mean Δ log P | SE | Sealed Δ |
| --- | ---: | --- | ---: | ---: | ---: |
| E1 | 1 | P1 VALUE − NONE | -0.055 | 0.010 | — |
| E1 | 1 | P2 VALUE − NONE | -0.137 | 0.011 | — |
| E1 | 1 | P3 exact − sentence | -0.027 | 0.019 | — |
| E1 | 1 | P3 exact − echo | 0.016 | 0.017 | — |
| E1 | 1 | P3 exact − NONE | -0.069 | 0.018 | — |
| E1 | 1 | P4 gold | -0.021 | 0.020 | — |
| E1 | 8 | P1 VALUE − NONE | 0.624 | 0.041 | — |
| E1 | 8 | P2 VALUE − NONE | -0.563 | 0.106 | — |
| E1 | 8 | P3 exact − sentence | -0.006 | 0.040 | — |
| E1 | 8 | P3 exact − echo | 0.083 | 0.043 | — |
| E1 | 8 | P3 exact − NONE | 0.588 | 0.051 | — |
| E1 | 8 | P4 gold | 0.041 | 0.029 | — |
| E2 | 1 | P1 VALUE − NONE | -0.134 | 0.011 | — |
| E2 | 1 | P2 VALUE − NONE | -0.210 | 0.010 | — |
| E2 | 1 | P3 exact − sentence | 0.007 | 0.017 | — |
| E2 | 1 | P3 exact − echo | 0.015 | 0.019 | — |
| E2 | 1 | P3 exact − NONE | -0.141 | 0.021 | — |
| E2 | 1 | P4 gold | -0.001 | 0.001 | — |
| E2 | 8 | P1 VALUE − NONE | 0.180 | 0.015 | — |
| E2 | 8 | P2 VALUE − NONE | 0.080 | 0.010 | — |
| E2 | 8 | P3 exact − sentence | 0.132 | 0.025 | — |
| E2 | 8 | P3 exact − echo | 0.193 | 0.024 | — |
| E2 | 8 | P3 exact − NONE | 0.561 | 0.036 | — |
| E2 | 8 | P4 gold | -0.010 | 0.012 | — |
| E3 | 1 | P1 VALUE − NONE | -0.085 | 0.011 | 0.018 |
| E3 | 1 | P2 VALUE − NONE | -0.102 | 0.008 | -0.009 |
| E3 | 1 | P3 exact − sentence | -0.054 | 0.018 | 0.004 |
| E3 | 1 | P3 exact − echo | -0.004 | 0.016 | -0.022 |
| E3 | 1 | P3 exact − NONE | -0.042 | 0.019 | 0.060 |
| E3 | 1 | P4 gold | 0.019 | 0.021 | — |
| E3 | 8 | P1 VALUE − NONE | 0.029 | 0.022 | 0.145 |
| E3 | 8 | P2 VALUE − NONE | 0.150 | 0.015 | -0.072 |
| E3 | 8 | P3 exact − sentence | -0.199 | 0.021 | 0.033 |
| E3 | 8 | P3 exact − echo | 0.008 | 0.024 | -0.175 |
| E3 | 8 | P3 exact − NONE | 0.572 | 0.045 | 0.480 |
| E3 | 8 | P4 gold | 0.023 | 0.022 | — |
| E4 | 1 | P1 VALUE − NONE | 0.121 | 0.012 | -0.023 |
| E4 | 1 | P2 VALUE − NONE | 0.076 | 0.010 | 0.011 |
| E4 | 1 | P3 exact − sentence | -0.050 | 0.019 | 0.007 |
| E4 | 1 | P3 exact − echo | -0.004 | 0.017 | 0.018 |
| E4 | 1 | P3 exact − NONE | 0.081 | 0.021 | -0.028 |
| E4 | 1 | P4 gold | 0.013 | 0.012 | — |
| E4 | 8 | P1 VALUE − NONE | 1.864 | 0.048 | -0.181 |
| E4 | 8 | P2 VALUE − NONE | 1.347 | 0.071 | 0.089 |
| E4 | 8 | P3 exact − sentence | -0.592 | 0.052 | 0.057 |
| E4 | 8 | P3 exact − echo | -0.178 | 0.057 | 0.140 |
| E4 | 8 | P3 exact − NONE | 1.535 | 0.066 | -0.221 |
| E4 | 8 | P4 gold | 0.044 | 0.029 | — |
| E5 | 1 | P1 VALUE − NONE | 0.108 | 0.012 | -0.023 |
| E5 | 1 | P2 VALUE − NONE | 0.066 | 0.009 | 0.011 |
| E5 | 1 | P3 exact − sentence | -0.008 | 0.019 | -0.000 |
| E5 | 1 | P3 exact − echo | 0.035 | 0.017 | -0.001 |
| E5 | 1 | P3 exact − NONE | 0.093 | 0.020 | 0.002 |
| E5 | 1 | P4 gold | -0.000 | 0.003 | — |
| E5 | 8 | P1 VALUE − NONE | 1.958 | 0.060 | -0.185 |
| E5 | 8 | P2 VALUE − NONE | 0.974 | 0.070 | 0.091 |
| E5 | 8 | P3 exact − sentence | 0.215 | 0.056 | -0.002 |
| E5 | 8 | P3 exact − echo | 0.345 | 0.061 | -0.009 |
| E5 | 8 | P3 exact − NONE | 1.874 | 0.063 | 0.014 |
| E5 | 8 | P4 gold | 0.063 | 0.040 | — |
| E6 | 1 | P1 VALUE − NONE | -0.098 | 0.011 | 0.009 |
| E6 | 1 | P2 VALUE − NONE | -0.077 | 0.009 | -0.005 |
| E6 | 1 | P3 exact − sentence | 0.032 | 0.016 | 0.008 |
| E6 | 1 | P3 exact − echo | -0.002 | 0.015 | -0.013 |
| E6 | 1 | P3 exact − NONE | -0.044 | 0.017 | 0.021 |
| E6 | 1 | P4 gold | 0.017 | 0.012 | — |
| E6 | 8 | P1 VALUE − NONE | -0.030 | 0.013 | 0.074 |
| E6 | 8 | P2 VALUE − NONE | -0.008 | 0.009 | -0.036 |
| E6 | 8 | P3 exact − sentence | 0.173 | 0.023 | 0.066 |
| E6 | 8 | P3 exact − echo | -0.055 | 0.024 | -0.105 |
| E6 | 8 | P3 exact − NONE | 0.146 | 0.024 | 0.165 |
| E6 | 8 | P4 gold | 0.004 | 0.012 | — |
| E7 | 1 | P1 VALUE − NONE | 0.009 | 0.012 | 0.006 |
| E7 | 1 | P2 VALUE − NONE | -0.016 | 0.009 | -0.003 |
| E7 | 1 | P3 exact − sentence | -0.056 | 0.016 | -0.003 |
| E7 | 1 | P3 exact − echo | 0.001 | 0.015 | 0.005 |
| E7 | 1 | P3 exact − NONE | 0.019 | 0.018 | -0.061 |
| E7 | 1 | P4 gold | 0.008 | 0.009 | — |
| E7 | 8 | P1 VALUE − NONE | -0.168 | 0.039 | 0.049 |
| E7 | 8 | P2 VALUE − NONE | -0.207 | 0.024 | -0.024 |
| E7 | 8 | P3 exact − sentence | -0.231 | 0.029 | -0.022 |
| E7 | 8 | P3 exact − echo | -0.116 | 0.032 | 0.038 |
| E7 | 8 | P3 exact − NONE | 0.363 | 0.049 | -0.489 |
| E7 | 8 | P4 gold | 0.021 | 0.021 | — |

| Prediction | Outcome | Statistic |
| --- | --- | --- |
| B1 | Failed | — |
| B2 | Failed | Holdout R² -0.271 |
| B3 | Passed | — |
| B4 | Failed | — |
| B5 | Failed | S8/S1 -1.341 |

### C. Closed reads

EM 13/50 (0.260 [0.140, 0.380]). F1 0.369 [0.254, 0.494]. Mean task time 2.438 s. J_sync 6/50. Prediction C **passed**. The registered D0′ (a′) reference had EM 17/50 and J_sync 9/50.

| Relay measure | Count (share) |
| --- | ---: |
| First-hop holder wrote NONE in wave 1 | 8/50 (0.160) |
| First-hop fact on the board after wave 1 | 22/50 (0.440) |
| Last-hop holder woken among tasks missing the last hop after wave 1 | 19/42 (0.452) |
| Woken last-hop holder posted the correct value | 7/19 (0.368) |
| Relay fill (ρ) | 2/42 (0.048) |

Woken outputs exact 8, sentence 28, echo 51, other 60, NONE 4.
Reader cap cuts 30/951 (0.032). Answerer cap cuts 1/53 (0.019). Unparsable answers 0/50 (0.000).

A used 107 of 720 GPU-lock seconds.

B used 2,850 of 10,800 GPU-lock seconds.

C used 187 of 1,800 GPU-lock seconds.

## Amendment 22

Both arms use eight optimizer steps per update. Each pass uses four minibatches split by task.

S logged 64 optimizer steps and used 3,314 of 14,400 GPU-lock seconds across closed holds.
BL-MAGRPO-8 logged 64 optimizer steps and used 2,317 of 14,400 GPU-lock seconds across closed holds.

S update 6 hit a CUDA illegal memory access during eager vLLM alias scoring. Across 20 boards the maximum log-probability difference from the training-side fallback was 0.157949 nats. The A60 limit is 0.001 nats, so this attempt supplied no training scores.
BL-MAGRPO-8 ran after S’s first hold failed. S then resumed at update 6 from its saved update-5 checkpoint and update-6 rollouts, using eager vLLM alias scoring.

| Readout | EM | F1 | Mean task s | Last hop | EM with last hop | EM without last hop | Relay fill | Answerer calls | Posted cards | Prompt | Cached | Completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0′ (a′) u0 | 0.340 [0.220, 0.480] | 0.425 [0.300, 0.556] | 1.080 | 11/50 | 11/11 | 6/39 | 3/42 | 1.000 | 4.840 | 6381.920 | 242.880 | 127.300 |
| S u4 | 0.440 [0.300, 0.580] | 0.520 [0.390, 0.646] | 1.409 | 25/50 | 17/25 | 5/25 | 5/30 | 1.020 | 9.680 | 9798.360 | 1911.360 | 142.720 |
| S u8 | 0.500 [0.360, 0.640] | 0.553 [0.424, 0.682] | 1.364 | 31/50 | 25/31 | 0/19 | 6/25 | 1.020 | 9.620 | 9646.140 | 1626.240 | 132.580 |
| BL-MAGRPO-8 u4 | 0.300 [0.180, 0.420] | 0.406 [0.284, 0.532] | 1.641 | 14/50 | 9/14 | 6/36 | 3/39 | 1.020 | 7.020 | 7623.220 | 591.360 | 179.700 |
| BL-MAGRPO-8 u8 | 0.340 [0.220, 0.480] | 0.398 [0.273, 0.530] | 1.719 | 16/50 | 12/16 | 5/34 | 2/36 | 1.080 | 9.000 | 8827.740 | 1246.080 | 201.720 |

| Readout | P(L1) | First-hop holder NONE | First hop after wave 1 | Last-hop holder woken | Last-hop holder right | Relay fill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D0′ (a′) u0 | 8/50 | 8/50 | 23/50 | 20/42 | 7/20 | 3/42 |
| S u4 | 20/50 | 0/50 | 27/50 | 23/30 | 7/23 | 5/30 |
| S u8 | 25/50 | 0/50 | 26/50 | 19/25 | 9/19 | 6/25 |
| BL-MAGRPO-8 u4 | 11/50 | 2/50 | 26/50 | 24/39 | 9/24 | 3/39 |
| BL-MAGRPO-8 u8 | 14/50 | 1/50 | 27/50 | 22/36 | 8/22 | 2/36 |

Update 0 uses the saved D0′ (a′) development readout. Each hop contributes only its first relay situation. Classification uses the holder’s output when the preceding hop is present and the current hop is missing. Sentence denotes a longer, non-echo value containing a normalized hop alias.

| Readout | Woken | Not woken | Exact | Sentence | Echo | Other | NONE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0′ (a′) u0 | 18 | 10 | 2/18 (0.111) | 6/18 (0.333) | 5/18 (0.278) | 3/18 (0.167) | 2/18 (0.111) |
| S u4 | 26 | 2 | 6/26 (0.231) | 3/26 (0.115) | 15/26 (0.577) | 2/26 (0.077) | 0/26 (0.000) |
| S u8 | 20 | 2 | 9/20 (0.450) | 1/20 (0.050) | 7/20 (0.350) | 3/20 (0.150) | 0/20 (0.000) |
| BL-MAGRPO-8 u4 | 19 | 10 | 0/19 (0.000) | 9/19 (0.474) | 3/19 (0.158) | 5/19 (0.263) | 2/19 (0.105) |
| BL-MAGRPO-8 u8 | 18 | 11 | 0/18 (0.000) | 9/18 (0.500) | 2/18 (0.111) | 6/18 (0.333) | 1/18 (0.056) |

| Readout | Reader cap cuts | Answerer cap cuts | Unparsable answers |
| --- | ---: | ---: | ---: |
| D0′ (a′) u0 | 43/924 (0.047) | 1/50 (0.020) | 0/50 (0.000) |
| S u4 | 26/1063 (0.024) | 2/51 (0.039) | 0/50 (0.000) |
| S u8 | 8/1056 (0.008) | 1/51 (0.020) | 0/50 (0.000) |
| BL-MAGRPO-8 u4 | 74/977 (0.076) | 2/51 (0.039) | 0/50 (0.000) |
| BL-MAGRPO-8 u8 | 101/1026 (0.098) | 2/54 (0.037) | 0/50 (0.000) |

| Injection probe | Unassisted last hop | Injected last hop | Paired difference | Skipped |
| --- | ---: | ---: | ---: | ---: |
| S u4 | 13/36 | 19/36 | 0.167 [0.000, 0.333] | 14 |
| S u8 | 16/36 | 20/36 | 0.111 [0.000, 0.243] | 14 |
| BL-MAGRPO-8 u4 | 9/36 | 18/36 | 0.250 [0.088, 0.417] | 14 |
| BL-MAGRPO-8 u8 | 10/36 | 16/36 | 0.167 [-0.029, 0.364] | 14 |

| Comparison | Paired ΔEM [95% CI] | Paired ΔF1 [95% CI] |
| --- | ---: | ---: |
| S u4 vs D0′ (a′) u0 | 0.100 [-0.060, 0.260] | 0.095 [-0.034, 0.223] |
| S u8 vs D0′ (a′) u0 | 0.160 [0.000, 0.300] | 0.128 [-0.004, 0.259] |
| BL-MAGRPO-8 u4 vs D0′ (a′) u0 | -0.040 [-0.160, 0.080] | -0.019 [-0.124, 0.089] |
| BL-MAGRPO-8 u8 vs D0′ (a′) u0 | 0.000 [-0.120, 0.120] | -0.027 [-0.121, 0.065] |
| S u4 vs BL-MAGRPO-8 u4 | 0.140 [0.000, 0.280] | 0.113 [-0.017, 0.243] |
| S u8 vs BL-MAGRPO-8 u8 | 0.160 [0.020, 0.300] | 0.154 [0.036, 0.276] |

| Update-8 prediction | S target · observed · result | BL-MAGRPO-8 target · observed · result |
| --- | --- | --- |
| T1 Exact share | 0.3–0.6 (point 0.51) · 0.450 · passed | 0.05–0.25 (point 0.14) · 0.000 · failed |
| T2 Sentence share | ≤ 0.25 · 0.050 · passed | ≥ 0.25 · 0.500 · passed |
| T3 Relay fill | 0.15–0.35 (point 0.26) · 0.240 · passed | ≤ 0.12 · 0.056 · passed |
| T4 Relay fill difference S − BL-MAGRPO-8 | ≥ 0.1 · 0.184 · passed | — |
| T5 EM count | 21–30 (point 25) · 25.000 · passed | 18–27 (point 23) · 17.000 · failed |
| T6 Change in cards/task | ≥ 1 · 4.780 · passed | ≤ 0 · 4.160 · failed |
| T7 Mean task seconds | 1.2–1.9 · 1.364 · passed | 0.9–1.3 · 1.719 · failed |

## Amendment 23

### Coupling

All cells use the same 64-rollout batch and eight optimizer steps. Entries are mean changes in log probability with paired 95% bootstrap intervals over problems.

| Credit | P1 VALUE − NONE | P2 VALUE − NONE | P3 exact − sentence | P3 exact − echo | P3 exact − NONE | P4 gold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full E5 | 1.958 [1.855, 2.069] | 0.974 [0.831, 1.111] | 0.215 [0.062, 0.380] | 0.345 [0.221, 0.461] | 1.874 [1.735, 2.002] | 0.063 [0.004, 0.156] |
| K1 | 2.051 [1.946, 2.161] | 1.079 [0.942, 1.213] | 0.188 [0.034, 0.349] | 0.392 [0.263, 0.519] | 1.997 [1.861, 2.124] | 0.061 [0.003, 0.154] |
| K2 | 0.952 [0.872, 1.040] | 0.643 [0.570, 0.716] | 0.176 [0.069, 0.281] | -0.079 [-0.178, 0.010] | 0.587 [0.436, 0.735] | -0.015 [-0.079, 0.026] |

K1 retained 26/100 nonzero E5 credits.
K2 retained 74/100 nonzero E5 credits.

### Distraction

Each board variant uses the readout's adapter and eight answerer draws with seeds 0–7. The full board and both deletions use the I8⁗ final-answer instruction. The random half uses a task-keyed seed and removes the floor of half the non-hop cards. Paired 95% bootstrap intervals cluster by problem, including across readouts.

| Readout | Boards | Rebuild | Cards removed | Sampled EM | s_sync | Cut | Unparsable | Mean distinct outputs / 8 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D0′ (a′) | 11 | Full | 0 | 0.932 [0.827, 1.000] | 0.563 [0.283, 0.833] | 0.0% | 0.0% | 1.27 |
| D0′ (a′) | 11 | Gold hops only | 18 | 0.909 [0.725, 1.000] | 0.537 [0.252, 0.808] | 0.0% | 0.0% | 1.36 |
| D0′ (a′) | 11 | Random half removed | 6 | 0.898 [0.688, 1.000] | 0.511 [0.232, 0.786] | 0.0% | 0.0% | 1.09 |
| S u4 | 25 | Full | 0 | 0.665 [0.482, 0.837] | 0.571 [0.395, 0.745] | 4.0% | 0.0% | 1.64 |
| S u4 | 25 | Gold hops only | 178 | 0.870 [0.761, 0.957] | 0.716 [0.563, 0.854] | 5.5% | 0.0% | 1.48 |
| S u4 | 25 | Random half removed | 82 | 0.730 [0.565, 0.880] | 0.608 [0.440, 0.768] | 4.0% | 0.0% | 1.52 |
| S u8 | 31 | Full | 0 | 0.806 [0.677, 0.919] | 0.726 [0.594, 0.848] | 3.2% | 0.0% | 1.48 |
| S u8 | 31 | Gold hops only | 217 | 0.875 [0.754, 0.969] | 0.830 [0.703, 0.937] | 3.2% | 0.0% | 1.13 |
| S u8 | 31 | Random half removed | 100 | 0.851 [0.722, 0.955] | 0.772 [0.638, 0.890] | 3.2% | 0.0% | 1.26 |
| BL-MAGRPO-8 u8 | 16 | Full | 0 | 0.766 [0.566, 0.938] | 0.640 [0.428, 0.844] | 0.0% | 0.0% | 1.38 |
| BL-MAGRPO-8 u8 | 16 | Gold hops only | 85 | 0.859 [0.705, 0.974] | 0.692 [0.478, 0.880] | 0.0% | 0.0% | 1.38 |
| BL-MAGRPO-8 u8 | 16 | Random half removed | 37 | 0.766 [0.569, 0.938] | 0.666 [0.452, 0.862] | 0.0% | 0.0% | 1.44 |
| Pooled | 83 | Full | 0 | 0.773 [0.642, 0.877] | 0.641 [0.518, 0.749] | 2.4% | 0.0% | 1.48 |
| Pooled | 83 | Gold hops only | 498 | 0.875 [0.784, 0.945] | 0.730 [0.617, 0.826] | 2.9% | 0.0% | 1.31 |
| Pooled | 83 | Random half removed | 225 | 0.804 [0.687, 0.901] | 0.667 [0.547, 0.773] | 2.4% | 0.0% | 1.35 |

| Readout | Gold-only minus full EM | EM effect per card | s_sync effect per card | Saved calls allowing MORE | s_sync path |
| --- | ---: | ---: | ---: | ---: | --- |
| D0′ (a′) | -0.023 [-0.107, 0.031] | -0.014 [-0.068, 0.025] | -0.016 [-0.043, 0.004] | 0 | eager_vllm |
| S u4 | 0.205 [0.037, 0.384] | 0.029 [0.005, 0.055] | 0.020 [-0.000, 0.042] | 3 | eager_vllm |
| S u8 | 0.069 [-0.071, 0.215] | 0.010 [-0.010, 0.030] | 0.015 [-0.002, 0.032] | 4 | eager_vllm |
| BL-MAGRPO-8 u8 | 0.094 [-0.074, 0.272] | 0.018 [-0.015, 0.051] | 0.010 [-0.018, 0.037] | 1 | eager_vllm |
| Pooled | 0.102 [-0.014, 0.230] | 0.017 [-0.002, 0.037] | 0.015 [-0.002, 0.031] | 8 | eager_vllm |

| Prediction | Outcome | Observed |
| --- | --- | --- |
| K-a | Passed | 1.079 |
| K-b | Passed | 2.051 |
| K-c | Failed | 0.952, 0.643 |
| D-a | Passed | 0.102 |
| D-b | Passed | 0.205 |
| D-c | Passed | 0.069, 0.205 |
| D-d | Passed | 0.773, 0.804, 0.875 |
| D-e | Failed | 0.015, 0.017 |

GPU-lock seconds were 77 for K1 and 93 for K2 (170/1800 combined), and 355/1800 for D.

## Amendment 24 — Published baselines at equal optimizer steps

Each update schedules 8 optimizer steps. The cap is 14,400 GPU-lock seconds per arm. Swarm predictions use each arm’s last evaluated update. Gold hops label readouts and credit classes.

| Readout | EM | F1 | Mean task s | Last hop | EM with last hop | EM without last hop | Relay fill | Answerer calls | Posted cards | Prompt | Cached | Completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0′ (a′) u0 | 0.340 [0.220, 0.480] | 0.425 [0.300, 0.556] | 1.080 | 11/50 | 11/11 | 6/39 | 3/42 | 1.000 | 4.840 | 6381.920 | 242.880 | 127.300 |
| S u8 | 0.500 [0.360, 0.640] | 0.553 [0.424, 0.682] | 1.364 | 31/50 | 25/31 | 0/19 | 6/25 | 1.020 | 9.620 | 9646.140 | 1626.240 | 132.580 |
| BL-CCPO u4 | 0.340 [0.220, 0.480] | 0.416 [0.292, 0.545] | 1.564 | 18/50 | 12/18 | 5/32 | 4/36 | 1.040 | 6.980 | 7959.360 | 813.120 | 139.840 |
| BL-CCPO u8 | 0.380 [0.260, 0.520] | 0.461 [0.337, 0.589] | 2.800 | 21/50 | 15/21 | 4/29 | 5/34 | 1.060 | 7.340 | 8110.240 | 1066.560 | 168.840 |
| BL-SHARP u4 | 0.400 [0.260, 0.540] | 0.507 [0.382, 0.631] | 3.390 | 20/50 | 14/20 | 6/30 | 3/33 | 1.000 | 10.780 | 9737.000 | 2270.400 | 184.540 |
| BL-MaxRL u4 | 0.320 [0.200, 0.460] | 0.440 [0.320, 0.564] | 3.173 | 11/50 | 10/11 | 6/39 | 2/41 | 1.000 | 7.220 | 7777.680 | 696.960 | 171.820 |
| BL-MaxRL u8 | 0.320 [0.200, 0.460] | 0.483 [0.363, 0.602] | 2.612 | 18/50 | 11/18 | 5/32 | 4/36 | 1.000 | 8.720 | 8721.000 | 1182.720 | 191.760 |
| BL-DrMAS-r2 u4 | 0.300 [0.180, 0.420] | 0.381 [0.261, 0.507] | 2.715 | 10/50 | 7/10 | 8/40 | 4/44 | 1.000 | 4.700 | 6572.560 | 327.360 | 134.100 |
| BL-DrMAS-r2 u8 | 0.260 [0.140, 0.380] | 0.361 [0.243, 0.486] | 2.063 | 13/50 | 7/13 | 6/37 | 4/41 | 1.040 | 5.680 | 7268.660 | 528.000 | 144.260 |
| BL-MAPPO u4 | 0.240 [0.120, 0.360] | 0.323 [0.208, 0.442] | 2.249 | 10/50 | 7/10 | 5/40 | 5/45 | 1.000 | 4.500 | 6442.940 | 337.920 | 129.660 |
| BL-MAPPO u8 | 0.280 [0.160, 0.400] | 0.360 [0.241, 0.483] | 1.317 | 10/50 | 8/10 | 6/40 | 4/44 | 1.020 | 4.340 | 6279.700 | 137.280 | 125.820 |
| BL-ATGRPO-8 u4 | 0.280 [0.160, 0.400] | 0.362 [0.246, 0.486] | 1.357 | 11/50 | 10/11 | 4/39 | 2/41 | 1.000 | 5.120 | 6818.100 | 496.320 | 120.180 |
| BL-LEAD-8 u4 | 0.240 [0.120, 0.360] | 0.347 [0.233, 0.469] | 1.534 | 10/50 | 6/10 | 6/40 | 4/44 | 1.060 | 5.780 | 7025.500 | 580.800 | 149.620 |
| BL-LEAD-8 u8 | 0.280 [0.160, 0.400] | 0.387 [0.268, 0.510] | 1.655 | 13/50 | 8/13 | 6/37 | 2/39 | 1.060 | 7.620 | 7962.840 | 950.400 | 174.520 |
| BL-1GRPO u4 | 0.320 [0.200, 0.460] | 0.410 [0.287, 0.540] | 0.542 | — | — | — | — | — | — | 2612.780 | 0.000 | 16.920 |
| BL-1GRPO u8 | 0.320 [0.200, 0.460] | 0.406 [0.283, 0.537] | 0.587 | — | — | — | — | — | — | 2612.780 | 0.000 | 19.280 |

| Readout | P(L1) | Woken | Not woken | Exact | Sentence | Echo | Other | NONE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0′ (a′) u0 | 8/50 | 18 | 10 | 2/18 (0.111) | 6/18 (0.333) | 5/18 (0.278) | 3/18 (0.167) | 2/18 (0.111) |
| S u8 | 25/50 | 20 | 2 | 9/20 (0.450) | 1/20 (0.050) | 7/20 (0.350) | 3/20 (0.150) | 0/20 (0.000) |
| BL-CCPO u4 | 14/50 | 21 | 6 | 2/21 (0.095) | 5/21 (0.238) | 11/21 (0.524) | 0/21 (0.000) | 3/21 (0.143) |
| BL-CCPO u8 | 16/50 | 18 | 8 | 2/18 (0.111) | 7/18 (0.389) | 6/18 (0.333) | 1/18 (0.056) | 2/18 (0.111) |
| BL-SHARP u4 | 17/50 | 17 | 7 | 0/17 (0.000) | 5/17 (0.294) | 1/17 (0.059) | 5/17 (0.294) | 6/17 (0.353) |
| BL-MaxRL u4 | 9/50 | 20 | 10 | 1/20 (0.050) | 7/20 (0.350) | 3/20 (0.150) | 7/20 (0.350) | 2/20 (0.100) |
| BL-MaxRL u8 | 14/50 | 19 | 8 | 0/19 (0.000) | 9/19 (0.474) | 2/19 (0.105) | 6/19 (0.316) | 2/19 (0.105) |
| BL-DrMAS-r2 u4 | 6/50 | 19 | 10 | 2/19 (0.105) | 7/19 (0.368) | 5/19 (0.263) | 3/19 (0.158) | 2/19 (0.105) |
| BL-DrMAS-r2 u8 | 9/50 | 15 | 10 | 1/15 (0.067) | 7/15 (0.467) | 4/15 (0.267) | 2/15 (0.133) | 1/15 (0.067) |
| BL-MAPPO u4 | 5/50 | 19 | 11 | 2/19 (0.105) | 8/19 (0.421) | 4/19 (0.211) | 3/19 (0.158) | 2/19 (0.105) |
| BL-MAPPO u8 | 6/50 | 17 | 11 | 2/17 (0.118) | 8/17 (0.471) | 5/17 (0.294) | 2/17 (0.118) | 0/17 (0.000) |
| BL-ATGRPO-8 u4 | 9/50 | 17 | 11 | 2/17 (0.118) | 5/17 (0.294) | 5/17 (0.294) | 2/17 (0.118) | 3/17 (0.176) |
| BL-LEAD-8 u4 | 6/50 | 18 | 13 | 2/18 (0.111) | 6/18 (0.333) | 4/18 (0.222) | 4/18 (0.222) | 2/18 (0.111) |
| BL-LEAD-8 u8 | 11/50 | 19 | 10 | 1/19 (0.053) | 7/19 (0.368) | 3/19 (0.158) | 6/19 (0.316) | 2/19 (0.105) |

| Arm | Updates completed | Optimizer steps | Closed GPU-lock s | Status |
| --- | ---: | ---: | ---: | --- |
| BL-CCPO | 8 | 64 | 13,571 | closed |
| BL-SHARP | 6 | 48 | 14,386 | closed |
| BL-MaxRL | 8 | 64 | 8,088 | closed |
| BL-DrMAS-r2 | 8 | 64 | 8,863 | closed |
| BL-MAPPO | 8 | 64 | 7,299 | closed |
| BL-COSAC | 3 | 24 | 14,371 | closed |
| BL-C3-8 | 1 | 8 | 8,863 | closed |
| BL-ATGRPO-8 | 6 | 48 | 14,034 | closed |
| BL-LEAD-8 | 8 | 64 | 6,404 | closed |
| BL-1GRPO | 8 | 64 | 1,751 | closed |

| Prediction | Registered target | Result |
| --- | --- | --- |
| U1 | Relay fill ≤ 0.15 | unmeasured |
| U2 | Woken-holder exact share ≤ 0.25 | unmeasured |
| U3 | Correct answers without last hop ≥ 2 | unmeasured |
| U4 | EM count ≤ 24 | unmeasured |
| F1 | P(L1) count ≥ 13 and EM count 17–25 | unmeasured |
| F2 | EM count 13–21 and P(L1) count ≤ 16 | passed |
| F3 | Counterfactual mean P(L1) exceeds broadcast mean by ≥ 4 items | unmeasured |
| F4 | EM count 14–23 | unmeasured |
| F5 | Positive holder-exact updates ≥ 7 for CCPO and C3-8, ≤ 6 for MaxRL, DrMAS-r2 and ATGRPO-8 | failed |

| Prediction | Arm | Observed | Result |
| --- | --- | --- | --- |
| U1 | BL-CCPO | relay fill 0.147 | passed |
| U1 | BL-SHARP | relay fill 0.091 | passed |
| U1 | BL-MaxRL | relay fill 0.111 | passed |
| U1 | BL-DrMAS-r2 | relay fill 0.098 | passed |
| U1 | BL-MAPPO | relay fill 0.091 | passed |
| U1 | BL-ATGRPO-8 | relay fill 0.049 | passed |
| U1 | BL-LEAD-8 | relay fill 0.051 | passed |
| U2 | BL-CCPO | exact share 0.111 | passed |
| U2 | BL-SHARP | exact share 0.000 | passed |
| U2 | BL-MaxRL | exact share 0.000 | passed |
| U2 | BL-DrMAS-r2 | exact share 0.067 | passed |
| U2 | BL-MAPPO | exact share 0.118 | passed |
| U2 | BL-ATGRPO-8 | exact share 0.118 | passed |
| U2 | BL-LEAD-8 | exact share 0.053 | passed |
| U3 | BL-CCPO | right without last hop 4.000 | passed |
| U3 | BL-SHARP | right without last hop 6.000 | passed |
| U3 | BL-MaxRL | right without last hop 5.000 | passed |
| U3 | BL-DrMAS-r2 | right without last hop 6.000 | passed |
| U3 | BL-MAPPO | right without last hop 6.000 | passed |
| U3 | BL-ATGRPO-8 | right without last hop 4.000 | passed |
| U3 | BL-LEAD-8 | right without last hop 6.000 | passed |
| U4 | BL-CCPO | EM count 19.000 | passed |
| U4 | BL-SHARP | EM count 20.000 | passed |
| U4 | BL-MaxRL | EM count 16.000 | passed |
| U4 | BL-DrMAS-r2 | EM count 13.000 | passed |
| U4 | BL-MAPPO | EM count 14.000 | passed |
| U4 | BL-ATGRPO-8 | EM count 14.000 | passed |
| U4 | BL-LEAD-8 | EM count 14.000 | passed |
| F1 | BL-CCPO | P(L1) count 16.000, EM count 19.000 | passed |
| F2 | BL-MaxRL | EM count 16.000, P(L1) count 14.000 | passed |
| F2 | BL-DrMAS-r2 | EM count 13.000, P(L1) count 9.000 | passed |
| F2 | BL-MAPPO | EM count 14.000, P(L1) count 6.000 | passed |
| F2 | BL-ATGRPO-8 | EM count 14.000, P(L1) count 9.000 | passed |
| F4 | BL-SHARP | EM count 20.000 | passed |
| F4 | BL-LEAD-8 | EM count 14.000 | passed |
| F5 | BL-CCPO | positive updates 6.000 | failed |
| F5 | BL-MaxRL | positive updates 7.000 | failed |
| F5 | BL-DrMAS-r2 | positive updates 6.000 | passed |

Wave-1 credit signs use the saved per-output advantages, including trained alternatives. Each cell shows the sign, summed advantage and output count.

| Arm | Update | Holder exact | Holder other | Non-holder |
| --- | ---: | --- | --- | --- |
| BL-CCPO | 1 | + 0.736859 (53) | − -1.47163 (103) | − -0.100599 (868) |
| BL-CCPO | 2 | + 1.31679 (58) | − -0.945367 (90) | − -1.6632 (876) |
| BL-CCPO | 3 | + 0.371153 (65) | − -0.308279 (79) | + 0.450823 (880) |
| BL-CCPO | 4 | + 1.20004 (69) | − -0.772284 (71) | − -0.524608 (884) |
| BL-CCPO | 5 | + 1.121 (70) | − -1.24471 (74) | − -0.317872 (880) |
| BL-CCPO | 6 | − -0.11547 (49) | − -0.446234 (87) | − -0.181434 (888) |
| BL-CCPO | 7 | + 1.03135 (61) | − -0.653564 (75) | + 0.282755 (888) |
| BL-CCPO | 8 | 0 0 (54) | − -0.0269489 (102) | − -0.132351 (868) |
| BL-SHARP | 1 | + 3.97486 (53) | − -3.97486 (103) | − -4.02664e-14 (868) |
| BL-SHARP | 2 | + 10.6114 (54) | − -10.6114 (94) | + 2.47322e-14 (876) |
| BL-SHARP | 3 | + 2.46923 (66) | − -2.46923 (78) | − -4.4171e-14 (880) |
| BL-SHARP | 4 | + 12.166 (59) | − -12.166 (81) | − -4.55866e-14 (884) |
| BL-SHARP | 5 | + 3.27402 (74) | − -3.27402 (70) | − -2.79965e-14 (880) |
| BL-SHARP | 6 | + 6.3685 (59) | − -6.3685 (77) | − -3.58116e-14 (888) |
| BL-MaxRL | 1 | + 0.999998 (53) | − -0.999998 (103) | − -2.77556e-15 (868) |
| BL-MaxRL | 2 | + 8.3333 (45) | − -8.3333 (103) | − -2.65343e-14 (876) |
| BL-MaxRL | 3 | − -0.999996 (58) | + 0.999996 (86) | − -1.32117e-14 (880) |
| BL-MaxRL | 4 | + 11.3333 (52) | − -11.3333 (88) | − -1.7264e-14 (884) |
| BL-MaxRL | 5 | + 3.66665 (50) | − -3.66665 (94) | − -1.55431e-15 (880) |
| BL-MaxRL | 6 | + 0.999996 (43) | − -0.999996 (93) | − -9.32587e-15 (888) |
| BL-MaxRL | 7 | + 1.66666 (54) | − -1.66666 (82) | − -2.38698e-15 (888) |
| BL-MaxRL | 8 | + 2.66666 (46) | − -2.66666 (110) | − -3.88578e-15 (868) |
| BL-DrMAS-r2 | 1 | − -0.54178 (53) | + 7.18471 (103) | + 9.51254 (868) |
| BL-DrMAS-r2 | 2 | + 0.280486 (37) | − -3.54619 (111) | + 2.19627 (876) |
| BL-DrMAS-r2 | 3 | + 1.15882 (49) | − -3.07329 (95) | − -0.118155 (880) |
| BL-DrMAS-r2 | 4 | + 6.46304 (44) | − -5.95008 (96) | − -3.58195 (884) |
| BL-DrMAS-r2 | 5 | + 7.0154 (42) | − -15.4466 (102) | − -2.77004 (880) |
| BL-DrMAS-r2 | 6 | − -2.57299 (35) | − -2.88811 (101) | − -6.08581 (888) |
| BL-DrMAS-r2 | 7 | + 2.48997 (43) | − -6.09087 (93) | + 1.17303 (888) |
| BL-DrMAS-r2 | 8 | + 1.89072 (43) | − -0.807152 (113) | + 0.882597 (868) |
| BL-MAPPO | 1 | + 3.68146 (48) | − -25.2169 (99) | − -92.0595 (877) |
| BL-MAPPO | 2 | + 14.5839 (54) | − -25.6459 (93) | − -10.7985 (877) |
| BL-MAPPO | 3 | + 14.828 (46) | − -13.0273 (101) | + 40.0819 (877) |
| BL-MAPPO | 4 | + 14.4687 (41) | − -25.2192 (106) | − -22.4004 (877) |
| BL-MAPPO | 5 | + 13.7175 (38) | − -18.9217 (105) | − -18.5625 (881) |
| BL-MAPPO | 6 | + 8.516 (41) | − -16.9381 (102) | − -32.9117 (881) |
| BL-MAPPO | 7 | + 13.2289 (46) | − -21.6869 (97) | + 3.36238 (881) |
| BL-MAPPO | 8 | + 20.531 (38) | − -20.2197 (105) | + 20.2777 (881) |
| BL-COSAC | 1 | + 1.10809 (53) | + 0.744813 (103) | + 4.09146 (868) |
| BL-COSAC | 2 | + 1.46531 (54) | − -0.226637 (94) | + 3.10396 (876) |
| BL-COSAC | 3 | + 0.65923 (57) | − -0.283795 (87) | + 2.49438 (880) |
| BL-C3-8 | 1 | + 5.5 (93) | − -5.5 (201) | 0 0 (1754) |
| BL-ATGRPO-8 | 1 | + 5.77347 (190) | − -5.77347 (398) | − -7.9714e-14 (3508) |
| BL-ATGRPO-8 | 2 | + 7.50554 (198) | − -7.50554 (390) | − -7.9492e-14 (3508) |
| BL-ATGRPO-8 | 3 | + 12.1243 (181) | − -12.1243 (407) | − -7.14984e-14 (3508) |
| BL-ATGRPO-8 | 4 | − -6.43929e-15 (199) | − -8.65974e-15 (389) | − -1.00586e-13 (3508) |
| BL-ATGRPO-8 | 5 | + 15.5884 (180) | − -15.5884 (392) | − -7.4829e-14 (3524) |
| BL-ATGRPO-8 | 6 | + 3.18864 (207) | − -3.18864 (365) | − -9.68114e-14 (3524) |
| BL-LEAD-8 | 1 | + 0.0204617 (53) | − -0.00908681 (103) | + 0.00416655 (868) |
| BL-LEAD-8 | 2 | + 0.0171508 (45) | − -0.00183948 (103) | − -0.00399757 (876) |
| BL-LEAD-8 | 3 | + 0.00333007 (56) | − -0.000243819 (88) | − -0.0130574 (880) |
| BL-LEAD-8 | 4 | + 0.0323485 (45) | + 0.00960231 (95) | − -0.0869527 (884) |
| BL-LEAD-8 | 5 | + 0.0382396 (46) | − -0.00678461 (98) | − -0.137464 (880) |
| BL-LEAD-8 | 6 | + 0.00688709 (36) | − -0.00823508 (100) | − -0.0322405 (888) |
| BL-LEAD-8 | 7 | + 0.00760444 (46) | − -0.000335237 (90) | − -0.0511223 (888) |
| BL-LEAD-8 | 8 | + 0.0018634 (43) | − -0.00613126 (113) | − -0.00125598 (868) |

## Common-session timing

A68 re-times the original ungated development evaluation with a fresh engine for each checkpoint. Rows follow the randomized order. Task times exclude model loading and the fixed decode probe after each ten-task block. The first-batch metrics use wave 1 for swarms and the only call for BL-1GRPO. Decode-step time uses the batch wall time divided by the longest completion. The EM and F1 values come from the recorded evaluations. Answer changes count exact differences in parsed text.

Task-rate ratios divide S’s mean task time by the checkpoint’s mean on the same tasks. The normalized ratio first divides task times by their block’s 128-token probe decode seconds per step. Intervals use paired 95% problem-cluster bootstraps.

The session used 1,396 of 1,800 GPU-lock seconds.

| Order | Checkpoint | EM | F1 | Load s | Mean s/task | Median s/task | First-token ms | Median ms/step | Answers changed | Task rate vs S [95% CI] | Probe-normalized task rate vs S [95% CI] |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | BL-1GRPO u8 | 0.320 | 0.406 | 35.172 | 0.429 | 0.377 | 282.9 | 57.5 | 3/50 | 3.169 [2.715, 3.656] | 3.159 [2.705, 3.645] |
| 2 | BL-DrMAS-r2 u8 | 0.260 | 0.361 | 36.349 | 1.457 | 1.372 | 412.6 | 40.2 | 6/50 | 0.934 [0.844, 1.045] | 0.933 [0.844, 1.044] |
| 3 | BL-LEAD-8 u8 | 0.280 | 0.387 | 35.696 | 1.636 | 1.660 | 412.7 | 33.7 | 4/50 | 0.831 [0.761, 0.914] | 0.830 [0.759, 0.912] |
| 4 | BL-SHARP u4 | 0.400 | 0.507 | 34.458 | 1.677 | 1.643 | 412.2 | 35.5 | 4/50 | 0.811 [0.747, 0.883] | 0.812 [0.747, 0.884] |
| 5 | D0′ (a′) | 0.340 | 0.425 | 42.807 | 1.083 | 1.029 | 363.9 | 39.7 | 0/50 | 1.256 [1.140, 1.395] | 1.106 [1.004, 1.229] |
| 6 | BL-MAGRPO-8 u8 | 0.340 | 0.398 | 35.654 | 1.694 | 1.628 | 409.4 | 37.9 | 8/50 | 0.803 [0.734, 0.884] | 0.799 [0.730, 0.879] |
| 7 | BL-MAPPO u8 | 0.280 | 0.360 | 35.047 | 1.301 | 1.185 | 414.4 | 45.9 | 3/50 | 1.046 [0.931, 1.193] | 1.045 [0.930, 1.192] |
| 8 | BL-COSAC (No completed ungated evaluation) | — | — | — | — | — | — | — | — | — | — |
| 9 | S u8 | 0.500 | 0.553 | 35.497 | 1.361 | 1.208 | 412.9 | 66.2 | 1/50 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| 10 | BL-C3-8 (No completed ungated evaluation) | — | — | — | — | — | — | — | — | — | — |
| 11 | BL-CCPO u8 | 0.380 | 0.461 | 35.680 | 1.595 | 1.565 | 411.6 | 36.4 | 3/50 | 0.853 [0.778, 0.937] | 0.852 [0.777, 0.935] |
| 12 | BL-ATGRPO-8 u4 | 0.280 | 0.362 | 35.959 | 1.318 | 1.213 | 414.9 | 47.9 | 4/50 | 1.032 [0.930, 1.167] | 1.032 [0.929, 1.167] |
| 13 | BL-MaxRL u8 | 0.320 | 0.483 | 35.948 | 1.661 | 1.585 | 412.9 | 38.4 | 6/50 | 0.819 [0.755, 0.893] | 0.818 [0.754, 0.892] |

## Amendment 25

### E0. H300 and deletion audit

H300 manifest SHA-256 `986bcc486f6fb2ce0f02d874001599c68fac6fa2053bdb949c4e7b787e175474`. Seed 20261207, with 156 2-hop, 94 3-hop, 50 4-hop questions. The sample follows the hop proportions in the full answerable MuSiQue development split and excludes the 50 Stage D evaluation questions and all tasks on the S training schedule. It shares 17 IDs with the broader project development file and 68 with the project test file, both derived from the same source split.

Each denominator is a posted card across the S training rollouts at updates 1–8. Injected cards are excluded from the denominator.

| Check | Cards | Share |
| --- | ---: | ---: |
| A recorded duplicate passes the validator after deleting the card | 599/4,592 | 13.04% |
| The card's reader was woken by more than one distinct value | 159/4,592 | 3.46% |
| The next recorded MORE call has a changed board prompt | 199/4,592 | 4.33% |
| The changed MORE call becomes final under the frontier rule | 18/4,592 | 0.39% |

For duplicates, the CPU audit rechecks saved candidates in posting order with just the target card removed and the other sampled outputs fixed. The training rescore removes the target and its wake cone from the final board and leaves suppressed candidates off the board. It keeps a child if any recorded parent survives and removes the child if all recorded parents are in the cone. For MORE, the CPU audit checks the next recorded answerer call after posting and recomputes its frontier on the cone-filtered board. The training rescore rebuilds the final answerer prompt at the original endpoint. A different prompt does not establish that the sampled decision would change.

### E1. Held-out evaluation

Fresh engines in the recorded random order, seed 20261207. EM intervals use 10,000 paired percentile resamples with seed 20261207. Long thinking uses the first 100 questions in blocks of ten and is paired with S on that subset. Default thinking uses the original explicit reasoning prompt with the native thinking switch off. Comparable task times are from serial tasks, excluding model loading and the fixed probe between blocks.

| Order | Checkpoint | Questions | EM | F1 | S minus row EM [95% CI] | Exact woken share | Mean s | Median s | TTFT ms | ms/step | S time / row time | Probe-normalized | Cut | Unparsable |
| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | D0′ (a′) | 300 | 0.307 | 0.396 | +0.107 [+0.047, +0.167] | 0.042 | 1.124 | 1.057 | 359.7 | 31.9 | 1.206 | 1.075 | 0.053 | 0.000 |
| 2 | BL-SHARP u4 | 300 | 0.380 | 0.467 | +0.033 [-0.023, +0.090] | 0.045 | 1.766 | 1.781 | 408.1 | 33.9 | 0.768 | 0.776 | 0.071 | 0.000 |
| 3 | BL-MAGRPO-8 u8 | 300 | 0.363 | 0.461 | +0.050 [-0.003, +0.107] | 0.036 | 1.728 | 1.739 | 406.2 | 35.2 | 0.784 | 0.790 | 0.093 | 0.000 |
| 4 | long-thinking | 100 | 0.630 | 0.738 | -0.210 [-0.320, -0.100] | — | — | — | — | — | — | — | 0.080 | 0.060 |
| 5 | direct | 300 | 0.323 | 0.435 | +0.090 [+0.037, +0.143] | — | 0.403 | 0.306 | 228.8 | 41.5 | 3.360 | 2.991 | 0.007 | 0.003 |
| 6 | default-thinking | 300 | 0.447 | 0.538 | -0.033 [-0.093, +0.030] | — | 5.434 | 3.460 | 232.5 | 12.5 | 0.249 | 0.222 | 0.223 | 0.220 |
| 7 | BL-1GRPO u8 | 300 | 0.343 | 0.466 | +0.070 [+0.017, +0.127] | — | 0.435 | 0.372 | 270.0 | 52.1 | 3.115 | 3.109 | 0.003 | 0.000 |
| 8 | S u8 | 300 | 0.413 | 0.506 | — | 0.291 | 1.356 | 1.247 | 399.1 | 63.6 | 1.000 | 1.000 | 0.008 | 0.000 |
| 9 | BL-CCPO u8 | 300 | 0.363 | 0.463 | +0.050 [-0.003, +0.107] | 0.087 | 1.513 | 1.434 | 399.2 | 33.0 | 0.896 | 0.895 | 0.052 | 0.000 |

### E2. Wave-1-only answering

The final answerer uses the recorded terminal seed for each matched full run.

| Checkpoint | Set | Questions | Full EM | Wave-1 EM | Full P(L) | Wave-1 P(L) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| D0′ (a′) | H300 | 300 | 0.307 | 0.267 | 0.363 | 0.263 |
| D0′ (a′) | dev50 | 50 | 0.340 | 0.240 | 0.220 | 0.160 |
| S | H300 | 300 | 0.413 | 0.380 | 0.573 | 0.483 |
| S | dev50 | 50 | 0.500 | 0.400 | 0.620 | 0.520 |
| BL-CCPO | H300 | 300 | 0.363 | 0.317 | 0.473 | 0.383 |
| BL-CCPO | dev50 | 50 | 0.380 | 0.320 | 0.420 | 0.340 |
| BL-SHARP | H300 | 300 | 0.380 | 0.330 | 0.477 | 0.397 |
| BL-SHARP | dev50 | 50 | 0.400 | 0.340 | 0.400 | 0.320 |

### E3. Rescore versus rerun

Each wave stratum was capped at its eligible count under A71. The keep replay regenerated calls after the recorded posting wave and had to reproduce the ordered final board exactly. Only successful keep replays entered the credit comparison. The E0 flags were recomputed on the saved evaluation rows. Credit metrics for the single wave-3+ card are unavailable.

| Group | Eligible | Registered draw | Drawn | Boards reproduced | Reproduction rate | Nonzero rerun | Sign agreement | Spearman | Mean absolute difference | R1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Pooled | 481 | 200 | 161 | 153 | 0.950 | 88 | 0.920 | 0.844 | 0.035 | passed |
| Wave 1 | 413 | 100 | 100 | 92 | 0.920 | 56 | 0.911 | 0.836 | 0.047 | passed |
| Wave 2 | 67 | 60 | 60 | 60 | 1.000 | 31 | 0.935 | 0.862 | 0.017 | passed |
| Wave 3+ | 1 | 40 | 1 | 1 | 1.000 | — | — | — | — | — |
| Duplicate re-admitted | — | — | 18 | 15 | 0.833 | 8 | 0.500 | 0.239 | 0.279 | — |
| Multiple wake values | — | — | 14 | 14 | 1.000 | 6 | 0.833 | 0.644 | 0.064 | — |
| Next MORE prompt changed | — | — | 10 | 7 | 0.700 | 7 | 0.714 | 0.000 | 0.148 | — |

### Registered predictions

- G1 passed.
- G2 passed.
- G3 passed.
- G4 passed.
- H1 passed.
- H2 passed.
- H3 failed.
- H4 passed.
- H5 passed.
- R1 passed.
- R2 failed.
- X1 n/a.
- X2 n/a.
- X3 n/a.
- X4 n/a.
- X5 n/a.
