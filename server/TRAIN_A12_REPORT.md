# I8″ Stage C training under Amendment 12

A posted VALUE matching a final-answer alias directly verifies the card. A card located in a paragraph containing a verified VALUE from another reader is verified right, regardless of its own VALUE. An eligible reader whose posted card comes from outside all of its anchor paragraphs is verified wrong. Roles come from the reader’s evidence.

The precision audit uses gold hop annotations after generation. A card carries its hop fact when its located paragraph is the annotated supporting paragraph and its VALUE contains a gold alias. Each annotated hop is counted separately for a share that owns multiple hops. The unannotated row records label counts for shares with no annotated hop. Precision is undefined when the label has no examples.

Update 0 reuses the untrained A1″ K=16 records and the saved default one-agent reference. The installed vLLM applies the reader adapter to the whole request. At c* = 0 the gate accepts each machine-checked card with positive critic probability. The gated update-0 row reuses A1″ where the critic accepted every eligible saved card.

## qwen35_9b

Parse gate 1807/1824 (0.991). Passed.

Equal schedule of 4 updates per arm. Completed GPU lock time 34614 s.

Prediction readout at the registered endpoint. C1 passed, C2 passed, C3 passed, C4 passed. C3 compares arms that produce a board.

| Arm | Update | Readout | Tasks | EM | F1 | ΔEM vs update 0 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 | GPU seconds |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared | 0 | ungated | 50 | 0.200 [0.100, 0.320] | 0.301 [0.193, 0.416] | — | -0.260 [-0.400, -0.120] | -0.193 [-0.318, -0.069] | -0.020 [-0.160, 0.120] | 0.010 [-0.130, 0.148] | 100.415 |
| O | 0 | gated | 50 | 0.200 [0.100, 0.320] | 0.301 [0.193, 0.416] | — | -0.260 [-0.400, -0.120] | -0.193 [-0.318, -0.069] | -0.020 [-0.160, 0.120] | 0.010 [-0.130, 0.148] | — |
| 1A | 0 | default | 50 | 0.460 [0.320, 0.600] | 0.495 [0.363, 0.628] | — | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | — | — | — |
| O | 2 | gated | 50 | 0.320 [0.200, 0.460] | 0.397 [0.273, 0.529] | 0.120 [0.000, 0.260] | -0.140 [-0.300, 0.020] | -0.097 [-0.242, 0.045] | 0.100 [-0.020, 0.240] | 0.106 [-0.041, 0.252] | 170.709 |
| O | 2 | ungated | 50 | 0.340 [0.220, 0.480] | 0.404 [0.278, 0.536] | 0.140 [0.020, 0.260] | -0.120 [-0.260, 0.020] | -0.091 [-0.220, 0.039] | 0.120 [-0.020, 0.260] | 0.113 [-0.044, 0.268] | 158.457 |
| O | 4 | gated | 50 | 0.340 [0.220, 0.480] | 0.420 [0.293, 0.547] | 0.140 [-0.020, 0.300] | -0.120 [-0.280, 0.040] | -0.075 [-0.218, 0.065] | 0.120 [-0.020, 0.260] | 0.129 [-0.022, 0.276] | 126.006 |
| O | 4 | ungated | 50 | 0.340 [0.220, 0.480] | 0.414 [0.288, 0.542] | 0.140 [-0.020, 0.300] | -0.120 [-0.280, 0.040] | -0.081 [-0.221, 0.060] | 0.120 [-0.020, 0.260] | 0.123 [-0.028, 0.270] | 129.038 |
| GT | 2 | ungated | 50 | 0.180 [0.080, 0.300] | 0.270 [0.167, 0.383] | -0.020 [-0.080, 0.040] | -0.280 [-0.440, -0.120] | -0.225 [-0.369, -0.081] | -0.040 [-0.180, 0.100] | -0.021 [-0.176, 0.134] | 133.129 |
| GT | 4 | ungated | 50 | 0.240 [0.120, 0.360] | 0.354 [0.240, 0.469] | 0.040 [-0.060, 0.140] | -0.220 [-0.400, -0.040] | -0.140 [-0.304, 0.025] | 0.020 [-0.140, 0.180] | 0.063 [-0.079, 0.206] | 127.278 |
| 1A | 2 | ungated | 50 | 0.500 [0.360, 0.640] | 0.544 [0.407, 0.676] | 0.040 [-0.080, 0.160] | 0.040 [-0.080, 0.160] | 0.049 [-0.067, 0.171] | — | — | 375.425 |
| 1A | 4 | ungated | 50 | 0.420 [0.280, 0.560] | 0.497 [0.371, 0.623] | -0.040 [-0.160, 0.060] | -0.040 [-0.160, 0.060] | 0.003 [-0.089, 0.096] | — | — | 458.491 |
| SF | 2 | ungated | 50 | 0.180 [0.080, 0.300] | 0.276 [0.173, 0.388] | -0.020 [-0.120, 0.080] | -0.280 [-0.440, -0.120] | -0.218 [-0.367, -0.070] | -0.040 [-0.180, 0.100] | -0.015 [-0.151, 0.120] | 136.657 |
| SF | 4 | ungated | 50 | 0.220 [0.120, 0.340] | 0.336 [0.223, 0.453] | 0.020 [-0.080, 0.120] | -0.240 [-0.400, -0.080] | -0.159 [-0.315, -0.003] | 0.000 [-0.120, 0.120] | 0.045 [-0.091, 0.177] | 210.087 |
| MC | 2 | ungated | 50 | 0.220 [0.120, 0.340] | 0.330 [0.218, 0.453] | 0.020 [-0.120, 0.160] | -0.240 [-0.400, -0.080] | -0.165 [-0.300, -0.035] | 0.000 [-0.140, 0.140] | 0.039 [-0.099, 0.177] | 155.420 |
| MC | 4 | ungated | 50 | 0.260 [0.140, 0.380] | 0.377 [0.258, 0.499] | 0.060 [-0.080, 0.200] | -0.200 [-0.320, -0.080] | -0.118 [-0.237, -0.008] | 0.040 [-0.080, 0.160] | 0.086 [-0.048, 0.216] | 153.104 |
| MX | 2 | ungated | 50 | 0.220 [0.120, 0.340] | 0.326 [0.216, 0.443] | 0.020 [-0.060, 0.120] | -0.240 [-0.400, -0.100] | -0.168 [-0.301, -0.036] | 0.000 [-0.140, 0.140] | 0.035 [-0.114, 0.185] | 125.038 |
| MX | 4 | ungated | 50 | 0.240 [0.120, 0.360] | 0.330 [0.214, 0.448] | 0.040 [-0.060, 0.160] | -0.220 [-0.400, -0.040] | -0.165 [-0.335, 0.002] | 0.020 [-0.120, 0.160] | 0.039 [-0.109, 0.181] | 128.192 |

At update 2, the gate rejected 0 checked cards. The two runs produced different answers on 7/50 (0.140) of paired items. Paired gated minus ungated EM was -0.020 [-0.080, 0.040].

At update 4, the gate rejected 0 checked cards. The two runs produced different answers on 6/50 (0.120) of paired items. Paired gated minus ungated EM was 0.000 [0.000, 0.000].

| Arm | Update | Readout | Hop facts among posted cards | Last hop wave 1 | Last hop by end | EM with last hop | EM without last hop | Mean reader waves | Mean task seconds | Median task seconds |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared | 0 | ungated | 41/247 (0.166) | 7/50 (0.140) | 8/50 (0.160) | 7.0/8 (0.875) | 3.0/42 (0.071) | 2.280 | 1.891 | 1.727 |
| O | 0 | gated | 41/247 (0.166) | 7/50 (0.140) | 8/50 (0.160) | 7.0/8 (0.875) | 3.0/42 (0.071) | 2.280 | 1.891 | 1.727 |
| O | 2 | gated | 65/492 (0.132) | 17/50 (0.340) | 18/50 (0.360) | 10.0/18 (0.556) | 6.0/32 (0.188) | 2.200 | 3.245 | 2.799 |
| O | 2 | ungated | 65/495 (0.131) | 18/50 (0.360) | 19/50 (0.380) | 12.0/19 (0.632) | 5.0/31 (0.161) | 2.220 | 2.994 | 2.812 |
| O | 4 | gated | 69/625 (0.110) | 22/50 (0.440) | 23/50 (0.460) | 15.0/23 (0.652) | 2.0/27 (0.074) | 2.020 | 2.371 | 2.260 |
| O | 4 | ungated | 70/625 (0.112) | 23/50 (0.460) | 24/50 (0.480) | 15.0/24 (0.625) | 2.0/26 (0.077) | 2.060 | 2.406 | 2.291 |
| GT | 2 | ungated | 56/319 (0.176) | 9/50 (0.180) | 10/50 (0.200) | 6.0/10 (0.600) | 3.0/40 (0.075) | 2.440 | 2.450 | 2.245 |
| GT | 4 | ungated | 57/339 (0.168) | 8/50 (0.160) | 8/50 (0.160) | 6.0/8 (0.750) | 6.0/42 (0.143) | 2.360 | 2.388 | 2.245 |
| SF | 2 | ungated | 53/301 (0.176) | 9/50 (0.180) | 10/50 (0.200) | 7.0/10 (0.700) | 2.0/40 (0.050) | 2.440 | 2.577 | 2.404 |
| SF | 4 | ungated | 55/332 (0.166) | 8/50 (0.160) | 10/50 (0.200) | 7.0/10 (0.700) | 4.0/40 (0.100) | 2.260 | 3.966 | 3.697 |
| MC | 2 | ungated | 65/510 (0.127) | 17/50 (0.340) | 18/50 (0.360) | 10.0/18 (0.556) | 1.0/32 (0.031) | 2.320 | 2.877 | 2.539 |
| MC | 4 | ungated | 68/691 (0.098) | 21/50 (0.420) | 21/50 (0.420) | 9.0/21 (0.429) | 4.0/29 (0.138) | 2.160 | 2.832 | 2.640 |
| MX | 2 | ungated | 50/295 (0.169) | 10/50 (0.200) | 10/50 (0.200) | 7.0/10 (0.700) | 4.0/40 (0.100) | 2.300 | 2.282 | 2.047 |
| MX | 4 | ungated | 61/360 (0.169) | 12/50 (0.240) | 13/50 (0.260) | 8.0/13 (0.615) | 4.0/37 (0.108) | 2.340 | 2.386 | 2.139 |

| Arm | Update | Readout | Hop | Verified right carrying fact | Verified wrong without fact |
| --- | ---: | --- | --- | ---: | ---: |
| shared | 0 | ungated | first | 0/0 (—) | 0/0 (—) |
| shared | 0 | ungated | middle | 0/0 (—) | 0/0 (—) |
| shared | 0 | ungated | last | 5/6 (0.833) | 0/0 (—) |
| shared | 0 | ungated | unannotated | 5 | 0 |
| O | 0 | gated | first | 0/0 (—) | 0/0 (—) |
| O | 0 | gated | middle | 0/0 (—) | 0/0 (—) |
| O | 0 | gated | last | 5/6 (0.833) | 0/0 (—) |
| O | 0 | gated | unannotated | 5 | 0 |
| O | 2 | gated | first | 1/1 (1.000) | 0/0 (—) |
| O | 2 | gated | middle | 1/1 (1.000) | 0/0 (—) |
| O | 2 | gated | last | 13/15 (0.867) | 0/0 (—) |
| O | 2 | gated | unannotated | 8 | 1 |
| O | 2 | ungated | first | 1/1 (1.000) | 0/0 (—) |
| O | 2 | ungated | middle | 1/1 (1.000) | 0/0 (—) |
| O | 2 | ungated | last | 14/16 (0.875) | 0/0 (—) |
| O | 2 | ungated | unannotated | 8 | 1 |
| O | 4 | gated | first | 0/0 (—) | 0/0 (—) |
| O | 4 | gated | middle | 1/2 (0.500) | 0/0 (—) |
| O | 4 | gated | last | 19/19 (1.000) | 1/1 (1.000) |
| O | 4 | gated | unannotated | 10 | 1 |
| O | 4 | ungated | first | 0/0 (—) | 0/0 (—) |
| O | 4 | ungated | middle | 1/2 (0.500) | 0/0 (—) |
| O | 4 | ungated | last | 19/19 (1.000) | 1/1 (1.000) |
| O | 4 | ungated | unannotated | 10 | 1 |
| GT | 2 | ungated | first | 0/0 (—) | 0/0 (—) |
| GT | 2 | ungated | middle | 1/2 (0.500) | 0/0 (—) |
| GT | 2 | ungated | last | 6/7 (0.857) | 0/0 (—) |
| GT | 2 | ungated | unannotated | 9 | 0 |
| GT | 4 | ungated | first | 1/1 (1.000) | 0/0 (—) |
| GT | 4 | ungated | middle | 1/2 (0.500) | 0/0 (—) |
| GT | 4 | ungated | last | 4/5 (0.800) | 0/0 (—) |
| GT | 4 | ungated | unannotated | 8 | 1 |
| SF | 2 | ungated | first | 1/1 (1.000) | 0/0 (—) |
| SF | 2 | ungated | middle | 1/2 (0.500) | 0/0 (—) |
| SF | 2 | ungated | last | 6/7 (0.857) | 0/0 (—) |
| SF | 2 | ungated | unannotated | 9 | 0 |
| SF | 4 | ungated | first | 1/1 (1.000) | 0/0 (—) |
| SF | 4 | ungated | middle | 0/0 (—) | 0/0 (—) |
| SF | 4 | ungated | last | 6/7 (0.857) | 0/0 (—) |
| SF | 4 | ungated | unannotated | 7 | 0 |
| MC | 2 | ungated | first | 1/1 (1.000) | 0/0 (—) |
| MC | 2 | ungated | middle | 2/2 (1.000) | 0/0 (—) |
| MC | 2 | ungated | last | 9/10 (0.900) | 0/0 (—) |
| MC | 2 | ungated | unannotated | 7 | 1 |
| MC | 4 | ungated | first | 0/0 (—) | 0/0 (—) |
| MC | 4 | ungated | middle | 1/1 (1.000) | 0/0 (—) |
| MC | 4 | ungated | last | 11/14 (0.786) | 0/0 (—) |
| MC | 4 | ungated | unannotated | 11 | 1 |
| MX | 2 | ungated | first | 1/1 (1.000) | 0/0 (—) |
| MX | 2 | ungated | middle | 1/2 (0.500) | 0/0 (—) |
| MX | 2 | ungated | last | 5/6 (0.833) | 0/0 (—) |
| MX | 2 | ungated | unannotated | 9 | 0 |
| MX | 4 | ungated | first | 1/1 (1.000) | 0/0 (—) |
| MX | 4 | ungated | middle | 1/1 (1.000) | 0/0 (—) |
| MX | 4 | ungated | last | 8/9 (0.889) | 0/0 (—) |
| MX | 4 | ungated | unannotated | 7 | 0 |

Arm O’s A3″ probe pairs the same development items with and without the penultimate-hop construction card at wave 1. Update 0 uses the saved A1″ and A3″ rollouts. Later rows use the evaluated reader adapter with ungated posting. The annotation supplies the card for this measurement only.

| Update | Wave-1 last hop unassisted | Wave-1 last hop injected | Paired change (95% CI) | Skipped | Probe GPU seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4/36 (0.111) | 2/36 (0.056) | -0.056 [-0.171, 0.054] | 14 | — |
| 2 | 14/36 (0.389) | 7/36 (0.194) | -0.194 [-0.364, -0.028] | 14 | 131.219 |
| 4 | 15/36 (0.417) | 12/36 (0.333) | -0.083 [-0.265, 0.094] | 14 | 77.466 |

Critic calibration holds out whole tasks within the critic training pool. Calibration bins are recorded in `results/train_a12/summary.json`.

| Critic update | Source tasks | Labeled outputs | Folds | Held-out Brier score |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 128 | 482 | 5 | 0.102 |
| 4 | 192 | 1349 | 5 | 0.129 |

## gemma4_12b

Parse gate 762/816 (0.934). Passed.

Prediction readout at the registered endpoint. C1 pending, C3 pending, C4 pending. C3 compares arms that produce a board.

| Arm | Update | Readout | Tasks | EM | F1 | ΔEM vs update 0 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 | GPU seconds |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared | 0 | ungated | 50 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | — | -0.520 [-0.660, -0.380] | -0.691 [-0.800, -0.577] | -0.240 [-0.360, -0.120] | -0.310 [-0.435, -0.190] | 49.293 |
| 1A | 0 | default | 50 | 0.520 [0.380, 0.660] | 0.691 [0.577, 0.800] | — | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | — | — | — |

| Arm | Update | Readout | Hop facts among posted cards | Last hop wave 1 | Last hop by end | EM with last hop | EM without last hop | Mean reader waves | Mean task seconds | Median task seconds |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared | 0 | ungated | 0/1 (0.000) | 0/50 (0.000) | 0/50 (0.000) | 0/0 (—) | 0.0/50 (0.000) | 1.020 | 0.985 | 0.945 |

| Arm | Update | Readout | Hop | Verified right carrying fact | Verified wrong without fact |
| --- | ---: | --- | --- | ---: | ---: |
| shared | 0 | ungated | first | 0/0 (—) | 0/0 (—) |
| shared | 0 | ungated | middle | 0/0 (—) | 0/0 (—) |
| shared | 0 | ungated | last | 0/0 (—) | 0/0 (—) |
| shared | 0 | ungated | unannotated | 0 | 0 |

Arm O’s A3″ probe pairs the same development items with and without the penultimate-hop construction card at wave 1. Update 0 uses the saved A1″ and A3″ rollouts. Later rows use the evaluated reader adapter with ungated posting. The annotation supplies the card for this measurement only.

| Update | Wave-1 last hop unassisted | Wave-1 last hop injected | Paired change (95% CI) | Skipped | Probe GPU seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0/36 (0.000) | 0/36 (0.000) | 0.000 [0.000, 0.000] | 14 | — |

Critic calibration holds out whole tasks within the critic training pool. Calibration bins are recorded in `results/train_a12/summary.json`.

| Critic update | Source tasks | Labeled outputs | Folds | Held-out Brier score |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 128 | 219 | 5 | 0.009 |

Per-evaluation hop, guided-write and timing tables are in `results/train_a12/summary.json`.

## Amendment 12 replay and optimizer

Each update uses two passes over four task minibatches. All arms use the same clipped surrogate with old log-probabilities recomputed by the training model before the first step. The sampled-versus-replayed differences are measured separately.

The padding check uses 64 sampled reader outputs from the first O batch. Pilot O and GT updates count toward the equal schedule. Model and vLLM engine stay resident within each GPU link, with checkpoint reloads across links. Each adapter version has a distinct vLLM request ID.

The policy-change readout uses the shared update-0 records. The runner recovers token IDs by replaying the saved requests with their original seeds and matching the decoded text and token count. Where that replay differs, it re-encodes the original visible text. A length difference can include an unrecorded stop token. The 1A readout uses its default one-agent completions. The update-0 change is zero by definition.

### qwen35_9b

| Padding | Outputs | Tokens | Mean abs. difference | P99 | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| left | 64 | 515 | 0.012821 | 0.173380 | 0.365510 |

The left replay passed the 0.02 nats per token mean-absolute-difference gate.

The projection selects 4 updates per arm (32 optimizer steps), with 34881 projected seconds of 43200 available.

| Arm | Update | Steps | Sampling s | Old log-probability and norms s | Steps s | Eval s | vLLM vs replay mean | P99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O | 1 | 8 | 101.104 | 942.537 | 1388.816 | — | 0.01257 | 0.18369 | 0.87267 |
| O | 2 | 8 | 131.967 | 1251.817 | 1610.826 | 967.454 | 0.01031 | 0.16818 | 0.71511 |
| O | 3 | 8 | 228.560 | 1289.135 | 1660.322 | — | 0.00893 | 0.16434 | 0.85975 |
| O | 4 | 8 | 146.904 | 1192.873 | 1247.108 | 450.507 | 0.00871 | 0.16926 | 0.56189 |
| GT | 1 | 8 | 114.656 | 184.354 | 293.512 | — | 0.01232 | 0.17981 | 0.79512 |
| GT | 2 | 8 | 122.807 | 152.348 | 438.906 | 243.435 | 0.01204 | 0.18404 | 0.71912 |
| GT | 3 | 8 | 128.681 | 159.693 | 301.522 | — | 0.01333 | 0.19584 | 1.07782 |
| GT | 4 | 8 | 120.032 | 147.367 | 300.179 | 237.433 | 0.01021 | 0.17878 | 0.54532 |
| 1A | 1 | 8 | 123.085 | 23.580 | 63.873 | — | 0.01082 | 0.16720 | 0.68557 |
| 1A | 2 | 8 | 139.683 | 24.371 | 57.356 | 819.317 | 0.01154 | 0.16352 | 0.81194 |
| 1A | 3 | 8 | 178.399 | 26.937 | 50.107 | — | 0.01062 | 0.16552 | 0.62514 |
| 1A | 4 | 8 | 141.562 | 33.881 | 18.096 | 480.905 | 0.00983 | 0.16250 | 0.40816 |
| SF | 1 | 8 | 91.155 | 123.699 | 400.322 | — | 0.01206 | 0.17814 | 1.51155 |
| SF | 2 | 8 | 175.482 | 207.612 | 272.567 | 248.117 | 0.01317 | 0.20590 | 12.60890 |
| SF | 3 | 8 | 138.776 | 171.172 | 514.102 | — | 0.01340 | 0.20071 | 0.64732 |
| SF | 4 | 8 | 177.923 | 149.895 | 407.105 | 361.956 | 0.00924 | 0.17222 | 0.71408 |
| MC | 1 | 8 | 93.122 | 121.973 | 1094.394 | — | 0.01220 | 0.17919 | 1.51155 |
| MC | 2 | 8 | 202.508 | 213.523 | 1344.932 | 267.087 | 0.01123 | 0.17819 | 2.66043 |
| MC | 3 | 8 | 156.670 | 232.676 | 1407.981 | — | 0.01044 | 0.18151 | 1.41363 |
| MC | 4 | 8 | 141.005 | 180.688 | 1202.732 | 263.336 | 0.00820 | 0.16137 | 0.64396 |
| MX | 1 | 8 | 89.272 | 122.397 | 302.374 | — | 0.01225 | 0.17886 | 1.63039 |
| MX | 2 | 8 | 112.827 | 132.733 | 220.966 | 235.266 | 0.01291 | 0.19167 | 5.53985 |
| MX | 3 | 8 | 131.495 | 166.018 | 212.956 | — | 0.01280 | 0.20010 | 0.53891 |
| MX | 4 | 8 | 117.347 | 145.754 | 253.048 | 238.360 | 0.00953 | 0.17467 | 0.94494 |

| Arm | Update | Fixed update-0 outputs | Tokens | Mean abs. policy change | Reconstructed | Length differences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| O | 2 | 1824 | 14150 | 0.195659 | 64 | 59 |
| O | 4 | 1824 | 14150 | 0.338491 | 64 | 59 |
| GT | 2 | 1824 | 14150 | 0.052722 | 64 | 59 |
| GT | 4 | 1824 | 14150 | 0.055914 | 64 | 59 |
| 1A | 2 | 50 | 25210 | 0.022965 | 37 | 24 |
| 1A | 4 | 50 | 25210 | 0.033402 | 37 | 24 |
| SF | 2 | 1824 | 14150 | 0.042640 | 64 | 59 |
| SF | 4 | 1824 | 14150 | 0.086976 | 64 | 59 |
| MC | 2 | 1824 | 14150 | 0.131557 | 64 | 59 |
| MC | 4 | 1824 | 14150 | 0.317716 | 64 | 59 |
| MX | 2 | 1824 | 14150 | 0.055128 | 64 | 59 |
| MX | 4 | 1824 | 14150 | 0.093094 | 64 | 59 |

### gemma4_12b

| Arm | Update | Steps | Sampling s | Old log-probability and norms s | Steps s | Eval s | vLLM vs replay mean | P99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |

| Arm | Update | Fixed update-0 outputs | Tokens | Mean abs. policy change | Reconstructed | Length differences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |

## A42 serving verification

The check teacher-forces each saved completion token at temperature 1. A and B use the same vLLM engine. C is unpadded Transformers replay with the PEFT adapter.

| Base | Comparison | Requests | Tokens | Mean absolute delta | P99 | Maximum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| qwen35_9b | A vs B, original adapter | 64 | 600 | 0.000000 | 0.000000 | 0.000000 |
| qwen35_9b | B vs C, original adapter | 64 | 600 | 0.103710 | 2.518026 | 3.346318 |
| qwen35_9b | A vs C | 64 | 600 | 0.103710 | 2.518026 | 3.346318 |
| qwen35_9b | A vs B, serving export | 64 | 600 | 0.103712 | 2.508267 | 3.399101 |
| qwen35_9b | B vs C, serving export | 64 | 600 | 0.007176 | 0.118328 | 0.231031 |

qwen35_9b vLLM applied nonzero LoRA weights in 0 modules with the original adapter.
The serving export applied nonzero weights in 80 modules.
The serving check passed the 0.02 nats per token mean gate.

### Earlier Qwen vLLM runs

These runs submitted the same unmodified text-only PEFT key prefix to the same vLLM conditional architecture. The original path left the trained adapter inactive. The trainers still produced and used the saved PEFT weights in Transformers.

| Run | Affected requests | How vLLM got the checkpoint |
| --- | --- | --- |
| Amendment 12 before A42 | O sampled updates 2 and 3 and evaluated update 2 via resident LoRA requests. | Resident engine, per-update request |
| Old I8″ Stage C | O, GT, SF, MC and MX sampled updates 2–4 and evaluated update 4. 1A sampled updates 2–3. | Engine startup, same request loader |
| Amendment 10 Stage B | C1 and C0 evaluated update 1. | Engine startup, same request loader |
| Amendment 07 S5 | T1, T2 and T4 sampled update 2 and evaluated on the 16-item slice. | Engine startup, same request loader |
| A28 S5 replay diagnostic | T1 update 2 cold and warm vLLM checks submitted the update-1 adapter. | Engine startup, same request loader |
| Stage 0 S-D | R1 and R2 sampled update 2. R2 also evaluated its saved adapter. | Engine startup, same request loader |

## Qwen before A42

The vLLM rollouts and evaluations below ran without an effective trained adapter. Their optimizer steps and replay statistics are preserved. The restart has a fresh GPU-hour cap.


A posted VALUE matching a final-answer alias directly verifies the card. A card located in a paragraph containing a verified VALUE from another reader is verified right, regardless of its own VALUE. An eligible reader whose posted card comes from outside all of its anchor paragraphs is verified wrong. Roles come from the reader’s evidence.

The precision audit uses gold hop annotations after generation. A card carries its hop fact when its located paragraph is the annotated supporting paragraph and its VALUE contains a gold alias. Each annotated hop is counted separately for a share that owns multiple hops. The unannotated row records label counts for shares with no annotated hop. Precision is undefined when the label has no examples.

Update 0 reuses the untrained A1″ K=16 records and the saved default one-agent reference. The installed vLLM applies the reader adapter to the whole request. At c* = 0 the gate accepts each machine-checked card with positive critic probability. The gated update-0 row reuses A1″ where the critic accepted every eligible saved card.

## qwen35_9b

Parse gate 1807/1824 (0.991). Passed.

Equal schedule of 4 updates per arm. Completed GPU lock time 9569 s.

Prediction readout at the registered endpoint. C1 pending, C2 pending, C3 pending, C4 pending. C3 compares arms that produce a board.

| Arm | Update | Readout | Tasks | EM | F1 | ΔEM vs update 0 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 | GPU seconds |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared | 0 | ungated | 50 | 0.200 [0.100, 0.320] | 0.301 [0.193, 0.416] | — | -0.260 [-0.400, -0.120] | -0.193 [-0.318, -0.069] | -0.020 [-0.160, 0.120] | 0.010 [-0.130, 0.148] | 100.415 |
| O | 0 | gated | 50 | 0.200 [0.100, 0.320] | 0.301 [0.193, 0.416] | — | -0.260 [-0.400, -0.120] | -0.193 [-0.318, -0.069] | -0.020 [-0.160, 0.120] | 0.010 [-0.130, 0.148] | — |
| 1A | 0 | default | 50 | 0.460 [0.320, 0.600] | 0.495 [0.363, 0.628] | — | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | — | — | — |
| O | 2 | gated | 50 | 0.200 [0.100, 0.320] | 0.288 [0.180, 0.403] | 0.000 [0.000, 0.000] | -0.260 [-0.400, -0.120] | -0.206 [-0.337, -0.081] | -0.020 [-0.160, 0.120] | -0.003 [-0.146, 0.139] | 172.156 |
| O | 2 | ungated | 50 | 0.200 [0.100, 0.320] | 0.288 [0.180, 0.403] | 0.000 [0.000, 0.000] | -0.260 [-0.400, -0.120] | -0.206 [-0.337, -0.081] | -0.020 [-0.160, 0.120] | -0.003 [-0.146, 0.139] | 250.429 |

At update 2, the gate rejected 0 checked cards. The two runs produced different answers on 0/50 (0.000) of paired items. Paired gated minus ungated EM was 0.000 [0.000, 0.000].

| Arm | Update | Readout | Hop facts among posted cards | Last hop wave 1 | Last hop by end | EM with last hop | EM without last hop | Mean reader waves | Mean task seconds | Median task seconds |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared | 0 | ungated | 41/247 (0.166) | 7/50 (0.140) | 8/50 (0.160) | 7.0/8 (0.875) | 3.0/42 (0.071) | 2.280 | 1.891 | 1.727 |
| O | 0 | gated | 41/247 (0.166) | 7/50 (0.140) | 8/50 (0.160) | 7.0/8 (0.875) | 3.0/42 (0.071) | 2.280 | 1.891 | 1.727 |
| O | 2 | gated | 41/255 (0.161) | 7/50 (0.140) | 8/50 (0.160) | 7.0/8 (0.875) | 3.0/42 (0.071) | 2.300 | 3.285 | 2.634 |
| O | 2 | ungated | 41/255 (0.161) | 7/50 (0.140) | 8/50 (0.160) | 7.0/8 (0.875) | 3.0/42 (0.071) | 2.300 | 4.805 | 4.156 |

| Arm | Update | Readout | Hop | Verified right carrying fact | Verified wrong without fact |
| --- | ---: | --- | --- | ---: | ---: |
| shared | 0 | ungated | first | 0/0 (—) | 0/0 (—) |
| shared | 0 | ungated | middle | 0/0 (—) | 0/0 (—) |
| shared | 0 | ungated | last | 5/6 (0.833) | 0/0 (—) |
| shared | 0 | ungated | unannotated | 5 | 0 |
| O | 0 | gated | first | 0/0 (—) | 0/0 (—) |
| O | 0 | gated | middle | 0/0 (—) | 0/0 (—) |
| O | 0 | gated | last | 5/6 (0.833) | 0/0 (—) |
| O | 0 | gated | unannotated | 5 | 0 |
| O | 2 | gated | first | 0/0 (—) | 0/0 (—) |
| O | 2 | gated | middle | 0/0 (—) | 0/0 (—) |
| O | 2 | gated | last | 5/6 (0.833) | 0/0 (—) |
| O | 2 | gated | unannotated | 5 | 0 |
| O | 2 | ungated | first | 0/0 (—) | 0/0 (—) |
| O | 2 | ungated | middle | 0/0 (—) | 0/0 (—) |
| O | 2 | ungated | last | 5/6 (0.833) | 0/0 (—) |
| O | 2 | ungated | unannotated | 5 | 0 |

Arm O’s A3″ probe pairs the same development items with and without the penultimate-hop construction card at wave 1. Update 0 uses the saved A1″ and A3″ rollouts. Later rows use the evaluated reader adapter with ungated posting. The annotation supplies the card for this measurement only.

| Update | Wave-1 last hop unassisted | Wave-1 last hop injected | Paired change (95% CI) | Skipped | Probe GPU seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4/36 (0.111) | 2/36 (0.056) | -0.056 [-0.171, 0.054] | 14 | — |
| 2 | 4/36 (0.111) | 3/36 (0.083) | -0.028 [-0.152, 0.094] | 14 | 134.154 |

Critic calibration holds out whole tasks within the critic training pool. Calibration bins are recorded in `results/train_a12/summary.json`.

| Critic update | Source tasks | Labeled outputs | Folds | Held-out Brier score |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 128 | 482 | 5 | 0.102 |

Per-evaluation hop, guided-write and timing tables are in `results/train_a12/summary.json`.

## Amendment 12 replay and optimizer

Each update uses two passes over four task minibatches. All arms use the same clipped surrogate with old log-probabilities recomputed by the training model before the first step. The sampled-versus-replayed differences are measured separately.

The padding check uses 64 sampled reader outputs from the first O batch. Pilot O and GT updates count toward the equal schedule. Model and vLLM engine stay resident within each GPU link, with checkpoint reloads across links. Each adapter version has a distinct vLLM request ID.

The policy-change readout uses the shared update-0 records. The runner recovers token IDs by replaying the saved requests with their original seeds and matching the decoded text and token count. Where that replay differs, it re-encodes the original visible text. A length difference can include an unrecorded stop token. The 1A readout uses its default one-agent completions. The update-0 change is zero by definition.

### qwen35_9b

| Padding | Outputs | Tokens | Mean abs. difference | P99 | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| left | 64 | 515 | 0.012821 | 0.173380 | 0.365510 |

The left replay passed the 0.02 nats per token mean-absolute-difference gate.

The projection selects 4 updates per arm (32 optimizer steps), with 31902 projected seconds of 43200 available.

| Arm | Update | Steps | Sampling s | Old log-probability and norms s | Steps s | Eval s | vLLM vs replay mean | P99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O | 1 | 8 | 108.989 | 1077.313 | 1498.166 | — | 0.01256 | 0.18357 | 0.87267 |
| O | 2 | 8 | 126.278 | 1078.406 | 1500.058 | 1014.023 | 0.09399 | 1.92252 | 5.69579 |
| GT | 1 | 8 | 96.431 | 163.795 | 225.503 | — | 0.01234 | 0.17995 | 0.79512 |

| Arm | Update | Fixed update-0 outputs | Tokens | Mean abs. policy change | Reconstructed | Length differences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| O | 2 | 1824 | 14152 | 0.223149 | 62 | 57 |
