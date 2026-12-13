# I8″ Stage C training

A posted VALUE matching a final-answer alias directly verifies the card. A card located in a paragraph containing a verified VALUE from another reader is verified right, regardless of its own VALUE. An eligible reader whose posted card comes from outside all of its anchor paragraphs is verified wrong. Roles come from the reader’s evidence.

The precision audit uses gold hop annotations after generation. A card carries its hop fact when its located paragraph is the annotated supporting paragraph and its VALUE contains a gold alias. Each annotated hop is counted separately for a share that owns multiple hops. The unannotated row records label counts for shares with no annotated hop. Precision is undefined when the label has no examples.

Update 0 reuses the untrained A1″ K=16 records and the saved default one-agent reference. The installed vLLM applies the reader adapter to the whole request. At c* = 0 the gate accepts each machine-checked card with positive critic probability. The gated update-0 row reuses A1″ where the critic accepted every eligible saved card.

## qwen35_9b

Parse gate 1807/1824 (0.991). Passed.

Equal schedule of 4 updates per arm. Completed GPU lock time 19606 s.

Prediction readout at the registered endpoint. C1 unmeasured at the registered endpoint, C2 unmeasured at the registered endpoint, C3 unmeasured at the registered endpoint, C4 unmeasured at the registered endpoint. C3 compares arms that produce a board.
The budgeted schedule ends before the registered 16-update endpoint.

| Arm | Update | Readout | Tasks | EM | F1 | ΔEM vs update 0 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 | GPU seconds |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared | 0 | ungated | 50 | 0.200 [0.100, 0.320] | 0.301 [0.193, 0.416] | — | -0.260 [-0.400, -0.120] | -0.193 [-0.318, -0.069] | -0.020 [-0.160, 0.120] | 0.010 [-0.130, 0.148] | 100.415 |
| O | 0 | gated | 50 | 0.200 [0.100, 0.320] | 0.301 [0.193, 0.416] | — | -0.260 [-0.400, -0.120] | -0.193 [-0.318, -0.069] | -0.020 [-0.160, 0.120] | 0.010 [-0.130, 0.148] | — |
| 1A | 0 | default | 50 | 0.460 [0.320, 0.600] | 0.495 [0.363, 0.628] | — | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | — | — | — |
| O | 4 | gated | 50 | 0.200 [0.100, 0.320] | 0.288 [0.180, 0.403] | 0.000 [0.000, 0.000] | -0.260 [-0.400, -0.120] | -0.206 [-0.337, -0.081] | -0.020 [-0.160, 0.120] | -0.003 [-0.146, 0.139] | 136.897 |
| O | 4 | ungated | 50 | 0.200 [0.100, 0.320] | 0.288 [0.180, 0.403] | 0.000 [0.000, 0.000] | -0.260 [-0.400, -0.120] | -0.206 [-0.337, -0.081] | -0.020 [-0.160, 0.120] | -0.003 [-0.146, 0.139] | 129.433 |
| GT | 4 | ungated | 50 | 0.200 [0.100, 0.320] | 0.288 [0.180, 0.403] | 0.000 [0.000, 0.000] | -0.260 [-0.400, -0.120] | -0.206 [-0.337, -0.081] | -0.020 [-0.160, 0.120] | -0.003 [-0.146, 0.139] | 123.667 |
| MX | 4 | ungated | 50 | 0.200 [0.100, 0.320] | 0.288 [0.180, 0.403] | 0.000 [0.000, 0.000] | -0.260 [-0.400, -0.120] | -0.206 [-0.337, -0.081] | -0.020 [-0.160, 0.120] | -0.003 [-0.146, 0.139] | 134.486 |
| MC | 4 | ungated | 50 | 0.200 [0.100, 0.320] | 0.288 [0.180, 0.403] | 0.000 [0.000, 0.000] | -0.260 [-0.400, -0.120] | -0.206 [-0.337, -0.081] | -0.020 [-0.160, 0.120] | -0.003 [-0.146, 0.139] | 157.163 |
| SF | 4 | ungated | 50 | 0.200 [0.100, 0.320] | 0.288 [0.180, 0.403] | 0.000 [0.000, 0.000] | -0.260 [-0.400, -0.120] | -0.206 [-0.337, -0.081] | -0.020 [-0.160, 0.120] | -0.003 [-0.146, 0.139] | 134.960 |

At update 4, the gate rejected 0 checked cards. The two runs produced different answers on 2/50 (0.040) of paired items. Paired gated minus ungated EM was 0.000 [0.000, 0.000].

| Arm | Update | Readout | Hop facts among posted cards | Last hop wave 1 | Last hop by end | EM with last hop | EM without last hop | Mean reader waves | Mean task seconds | Median task seconds |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared | 0 | ungated | 41/247 (0.166) | 7/50 (0.140) | 8/50 (0.160) | 7.0/8 (0.875) | 3.0/42 (0.071) | 2.280 | 1.891 | 1.727 |
| O | 0 | gated | 41/247 (0.166) | 7/50 (0.140) | 8/50 (0.160) | 7.0/8 (0.875) | 3.0/42 (0.071) | 2.280 | 1.891 | 1.727 |
| O | 4 | gated | 41/255 (0.161) | 7/50 (0.140) | 8/50 (0.160) | 7.0/8 (0.875) | 3.0/42 (0.071) | 2.300 | 2.592 | 2.197 |
| O | 4 | ungated | 42/255 (0.165) | 7/50 (0.140) | 9/50 (0.180) | 7.0/9 (0.778) | 3.0/41 (0.073) | 2.300 | 2.442 | 2.165 |
| GT | 4 | ungated | 41/255 (0.161) | 7/50 (0.140) | 8/50 (0.160) | 7.0/8 (0.875) | 3.0/42 (0.071) | 2.300 | 2.329 | 2.070 |
| MX | 4 | ungated | 42/256 (0.164) | 7/50 (0.140) | 9/50 (0.180) | 7.0/9 (0.778) | 3.0/41 (0.073) | 2.300 | 2.544 | 2.228 |
| MC | 4 | ungated | 41/255 (0.161) | 7/50 (0.140) | 8/50 (0.160) | 7.0/8 (0.875) | 3.0/42 (0.071) | 2.300 | 2.991 | 2.570 |
| SF | 4 | ungated | 41/255 (0.161) | 7/50 (0.140) | 8/50 (0.160) | 7.0/8 (0.875) | 3.0/42 (0.071) | 2.300 | 2.554 | 2.241 |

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
| O | 4 | gated | first | 0/0 (—) | 0/0 (—) |
| O | 4 | gated | middle | 0/0 (—) | 0/0 (—) |
| O | 4 | gated | last | 5/6 (0.833) | 0/0 (—) |
| O | 4 | gated | unannotated | 5 | 0 |
| O | 4 | ungated | first | 0/0 (—) | 0/0 (—) |
| O | 4 | ungated | middle | 0/0 (—) | 0/0 (—) |
| O | 4 | ungated | last | 6/7 (0.857) | 0/0 (—) |
| O | 4 | ungated | unannotated | 5 | 0 |
| GT | 4 | ungated | first | 0/0 (—) | 0/0 (—) |
| GT | 4 | ungated | middle | 0/0 (—) | 0/0 (—) |
| GT | 4 | ungated | last | 5/6 (0.833) | 0/0 (—) |
| GT | 4 | ungated | unannotated | 5 | 0 |
| MX | 4 | ungated | first | 0/0 (—) | 0/0 (—) |
| MX | 4 | ungated | middle | 0/0 (—) | 0/0 (—) |
| MX | 4 | ungated | last | 6/7 (0.857) | 0/0 (—) |
| MX | 4 | ungated | unannotated | 5 | 0 |
| MC | 4 | ungated | first | 0/0 (—) | 0/0 (—) |
| MC | 4 | ungated | middle | 0/0 (—) | 0/0 (—) |
| MC | 4 | ungated | last | 5/6 (0.833) | 0/0 (—) |
| MC | 4 | ungated | unannotated | 5 | 0 |
| SF | 4 | ungated | first | 0/0 (—) | 0/0 (—) |
| SF | 4 | ungated | middle | 0/0 (—) | 0/0 (—) |
| SF | 4 | ungated | last | 5/6 (0.833) | 0/0 (—) |
| SF | 4 | ungated | unannotated | 5 | 0 |

Arm O’s A3″ probe pairs the same development items with and without the penultimate-hop construction card at wave 1. Update 0 uses the saved A1″ and A3″ rollouts. Later rows use the evaluated reader adapter with ungated posting. The annotation supplies the card for this measurement only.

| Update | Wave-1 last hop unassisted | Wave-1 last hop injected | Paired change (95% CI) | Skipped | Probe GPU seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4/36 (0.111) | 2/36 (0.056) | -0.056 [-0.171, 0.054] | 14 | — |
| 4 | 4/36 (0.111) | 3/36 (0.083) | -0.028 [-0.152, 0.094] | 14 | 85.649 |

Critic calibration holds out whole tasks within the critic training pool. Calibration bins are recorded in `results/train_v4pp/summary.json`.

| Critic update | Source tasks | Labeled outputs | Folds | Held-out Brier score |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 128 | 482 | 5 | 0.102 |
| 4 | 192 | 1383 | 5 | 0.077 |

| Arm | Updates saved | Sampling seconds | Replay and update seconds | Model loading seconds | Max absolute PPO token log-probability difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| O | 4 | 485.076 | 6711.242 | 360.181 | — |
| GT | 4 | 464.792 | 719.554 | 352.685 | 15.035 |
| MX | 4 | 503.055 | 656.860 | 392.743 | 9.647 |
| MC | 4 | 491.147 | 2600.350 | 445.210 | 16.542 |
| SF | 4 | 519.169 | 827.034 | 461.199 | — |
| 1A | 3 | 413.100 | 99.833 | 392.543 | 0.819 |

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

Critic calibration holds out whole tasks within the critic training pool. Calibration bins are recorded in `results/train_v4pp/summary.json`.

| Critic update | Source tasks | Labeled outputs | Folds | Held-out Brier score |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 128 | 219 | 5 | 0.009 |

Per-evaluation hop, guided-write and timing tables are in `results/train_v4pp/summary.json`.
