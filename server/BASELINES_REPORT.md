# Amendment 19 — published baseline methods

Metrics use the same 50 development tasks and paired 95% problem-cluster bootstrap intervals. Training GPU seconds are cumulative through the update shown. Each arm has a cap of 14,400 GPU-lock seconds. The lock column counts closed holds. Amendment 19 uses 1 optimizer step per update (8 in total for a full run). Amendment 22 BL-MAGRPO-8 uses 8 optimizer steps per update (64 in total for a full run). The table shows cumulative steps through the displayed update. Amendment 24 also uses eight steps per update. A19 rows skipped under A62 are historical. The interrupted BL-SHARP link is excluded from the A24 restart.

Cross-arm speed comparisons use the common-session timing table. The original task times remain in the evaluation table for the run history.

The COSAC and C3 partial checkpoints were evaluated on dev50 in Amendment 33 X1. Their paired differences against D0′ (a′) use 10,000 resamples with seed 20261207.

| Arm | Update | Optimizer steps per update / total | EM | F1 | Mean task s | Training GPU s | GPU-lock s | P(L) | q_L | Relay fill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BL-MAGRPO | 4 | 1 / 4 | 0.380 [0.260, 0.520] | 0.452 [0.326, 0.583] | 2.203 | 1235.355 | — | 11/50 | 9/11 | 3/42 |
| BL-MAGRPO | 8 | 1 / 8 | 0.360 [0.240, 0.500] | 0.435 [0.311, 0.565] | 2.282 | 2700.200 | 3,048 | 12/50 | 12/12 | 3/41 |
| BL-MAGRPO-8 | 4 | 8 / 32 | 0.300 [0.180, 0.420] | 0.406 [0.284, 0.532] | 1.641 | 880.236 | — | 14/50 | 9/14 | 3/39 |
| BL-MAGRPO-8 | 8 | 8 / 64 | 0.340 [0.220, 0.480] | 0.398 [0.273, 0.530] | 1.719 | 1959.661 | 2,317 | 16/50 | 12/16 | 2/36 |
| BL-C3 | 4 | 1 / 4 | 0.320 [0.200, 0.460] | 0.401 [0.279, 0.528] | 2.420 | 12432.113 | 14,374 | 14/50 | 10/14 | 5/41 |
| BL-DrMAS (content-rejection penalties) | 4 | 1 / 4 | 0.180 [0.080, 0.300] | 0.221 [0.119, 0.336] | 0.829 | 1107.143 | — | 5/50 | 3/5 | 2/47 |
| BL-DrMAS (content-rejection penalties) | 8 | 1 / 8 | 0.060 [0.000, 0.140] | 0.099 [0.033, 0.179] | 0.603 | 1918.252 | 2,103 | 0/50 | 0/0 | 0/50 |
| BL-ATGRPO | 4 | 1 / 4 | 0.340 [0.220, 0.480] | 0.413 [0.290, 0.543] | 1.459 | 3516.381 | — | 12/50 | 10/12 | 5/43 |
| BL-ATGRPO | 8 | 1 / 8 | 0.380 [0.240, 0.520] | 0.438 [0.310, 0.571] | 1.604 | 7854.081 | 8,170 | 18/50 | 14/18 | 6/38 |
| BL-LEAD | 4 | 1 / 4 | 0.380 [0.240, 0.520] | 0.458 [0.335, 0.585] | 1.371 | 1507.544 | — | 10/50 | 10/10 | 4/44 |
| BL-LEAD | 8 | 1 / 8 | 0.380 [0.240, 0.520] | 0.462 [0.340, 0.591] | 1.355 | 3121.602 | 3,335 | 11/50 | 10/11 | 3/42 |
| BL-SHARP | A19 unrun (A62) | 1 / — | — | — | — | — | — | — | — | — |
| BL-CCPO | A19 unrun (A62) | 1 / — | — | — | — | — | — | — | — | — |
| BL-COSAC | A19 unrun (A62) | 1 / — | — | — | — | — | — | — | — | — |
| BL-MaxRL | A19 unrun (A62) | 1 / — | — | — | — | — | — | — | — | — |
| L (MaxRL variant) | 4 | 1 / 4 | 0.320 [0.200, 0.460] | 0.418 [0.295, 0.545] | 1.657 | 1439.170 | 1,983 | 10/50 | 7/10 | 3/43 |
| BL-1GRPO | A19 unrun (A62) | 1 / — | — | — | — | — | — | — | — | — |
| BL-MAPPO | A19 unrun (A62) | 1 / — | — | — | — | — | — | — | — | — |
| BL-DrMAS-r2 | A19 unrun (A62) | 1 / — | — | — | — | — | — | — | — | — |
| BL-CCPO (A24) | 4 | 8 / 32 | 0.340 [0.220, 0.480] | 0.416 [0.292, 0.545] | 1.564 | 5219.749 | — | 18/50 | 12/18 | 4/36 |
| BL-CCPO (A24) | 8 | 8 / 64 | 0.380 [0.260, 0.520] | 0.461 [0.337, 0.589] | 2.800 | 13160.803 | 13,571 | 21/50 | 15/21 | 5/34 |
| BL-SHARP (A24) | 4 | 8 / 32 | 0.400 [0.260, 0.540] | 0.507 [0.382, 0.631] | 3.390 | 8494.160 | — | 20/50 | 14/20 | 3/33 |
| BL-SHARP (A24) | 6 | 8 / 48 | — | — | — | 13720.269 | 14,386 | — | — | — |
| BL-MaxRL (A24) | 4 | 8 / 32 | 0.320 [0.200, 0.460] | 0.440 [0.320, 0.564] | 3.173 | 3506.841 | — | 11/50 | 10/11 | 2/41 |
| BL-MaxRL (A24) | 8 | 8 / 64 | 0.320 [0.200, 0.460] | 0.483 [0.363, 0.602] | 2.612 | 7532.109 | 8,088 | 18/50 | 11/18 | 4/36 |
| BL-DrMAS-r2 (A24) | 4 | 8 / 32 | 0.300 [0.180, 0.420] | 0.381 [0.261, 0.507] | 2.715 | 3836.351 | — | 10/50 | 7/10 | 4/44 |
| BL-DrMAS-r2 (A24) | 8 | 8 / 64 | 0.260 [0.140, 0.380] | 0.361 [0.243, 0.486] | 2.063 | 8314.311 | 8,863 | 13/50 | 7/13 | 4/41 |
| BL-MAPPO (A24) | 4 | 8 / 32 | 0.240 [0.120, 0.360] | 0.323 [0.208, 0.442] | 2.249 | 3550.523 | — | 10/50 | 7/10 | 5/45 |
| BL-MAPPO (A24) | 8 | 8 / 64 | 0.280 [0.160, 0.400] | 0.360 [0.241, 0.483] | 1.317 | 6879.419 | 7,299 | 10/50 | 8/10 | 4/44 |
| BL-COSAC (A24) | After 3 updates | 8 / 24 | 0.360 [0.240, 0.500] | 0.433 [0.307, 0.563] | 1.469 | 11209.406 | 14,371 | 13/50 | 11/13 | 5/42 |
| BL-C3-8 | After 1 update | 8 / 8 | 0.340 [0.220, 0.480] | 0.396 [0.271, 0.528] | 1.394 | 5313.113 | 8,863 | 11/50 | 9/11 | 5/44 |
| BL-ATGRPO-8 | 4 | 8 / 32 | 0.280 [0.160, 0.400] | 0.362 [0.246, 0.486] | 1.357 | 9615.731 | — | 11/50 | 10/11 | 2/41 |
| BL-ATGRPO-8 | 6 | 8 / 48 | — | — | — | 13682.056 | 14,034 | — | — | — |
| BL-LEAD-8 | 4 | 8 / 32 | 0.240 [0.120, 0.360] | 0.347 [0.233, 0.469] | 1.534 | 2910.443 | — | 10/50 | 6/10 | 4/44 |
| BL-LEAD-8 | 8 | 8 / 64 | 0.280 [0.160, 0.400] | 0.387 [0.268, 0.510] | 1.655 | 6164.314 | 6,404 | 13/50 | 8/13 | 2/39 |
| BL-1GRPO (A24) | 4 | 8 / 32 | 0.320 [0.200, 0.460] | 0.410 [0.287, 0.540] | 0.542 | 791.987 | — | — | — | — |
| BL-1GRPO (A24) | 8 | 8 / 64 | 0.320 [0.200, 0.460] | 0.406 [0.283, 0.537] | 0.587 | 1631.650 | 1,751 | — | — | — |

| Arm | Update | ΔEM vs F u8 | ΔF1 vs F u8 | ΔEM vs D0′ (a′) | ΔF1 vs D0′ (a′) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BL-MAGRPO | 4 | — | — | 0.040 [-0.060, 0.160] | 0.027 [-0.077, 0.133] |
| BL-MAGRPO | 8 | — | — | 0.020 [-0.100, 0.140] | 0.010 [-0.102, 0.122] |
| BL-MAGRPO-8 | 4 | — | — | -0.040 [-0.160, 0.080] | -0.019 [-0.124, 0.089] |
| BL-MAGRPO-8 | 8 | — | — | 0.000 [-0.120, 0.120] | -0.027 [-0.121, 0.065] |
| BL-C3 | 4 | — | — | -0.020 [-0.160, 0.120] | -0.024 [-0.140, 0.095] |
| BL-DrMAS (content-rejection penalties) | 4 | — | — | -0.160 [-0.300, -0.040] | -0.204 [-0.333, -0.076] |
| BL-DrMAS (content-rejection penalties) | 8 | — | — | -0.280 [-0.440, -0.140] | -0.326 [-0.472, -0.184] |
| BL-ATGRPO | 4 | — | — | 0.000 [-0.140, 0.140] | -0.012 [-0.125, 0.103] |
| BL-ATGRPO | 8 | — | — | 0.040 [-0.100, 0.180] | 0.013 [-0.101, 0.131] |
| BL-LEAD | 4 | — | — | 0.040 [-0.080, 0.160] | 0.033 [-0.084, 0.152] |
| BL-LEAD | 8 | — | — | 0.040 [-0.080, 0.160] | 0.037 [-0.075, 0.152] |
| L (MaxRL variant) | 4 | — | — | -0.020 [-0.160, 0.120] | -0.007 [-0.136, 0.127] |
| BL-CCPO (A24) | 4 | — | — | 0.000 [-0.140, 0.140] | -0.009 [-0.118, 0.099] |
| BL-CCPO (A24) | 8 | — | — | 0.040 [-0.080, 0.160] | 0.036 [-0.068, 0.138] |
| BL-SHARP (A24) | 4 | — | — | 0.060 [-0.100, 0.220] | 0.082 [-0.041, 0.206] |
| BL-MaxRL (A24) | 4 | — | — | -0.020 [-0.140, 0.100] | 0.015 [-0.093, 0.126] |
| BL-MaxRL (A24) | 8 | — | — | -0.020 [-0.180, 0.120] | 0.058 [-0.071, 0.184] |
| BL-DrMAS-r2 (A24) | 4 | — | — | -0.040 [-0.160, 0.080] | -0.044 [-0.156, 0.066] |
| BL-DrMAS-r2 (A24) | 8 | — | — | -0.080 [-0.200, 0.040] | -0.064 [-0.164, 0.033] |
| BL-MAPPO (A24) | 4 | — | — | -0.100 [-0.240, 0.040] | -0.102 [-0.232, 0.025] |
| BL-MAPPO (A24) | 8 | — | — | -0.060 [-0.180, 0.060] | -0.065 [-0.187, 0.053] |
| BL-COSAC (A24) | After 3 updates | — | — | 0.020 [-0.100, 0.160] | 0.008 [-0.115, 0.131] |
| BL-C3-8 | After 1 update | — | — | 0.000 [-0.120, 0.120] | -0.029 [-0.145, 0.086] |
| BL-ATGRPO-8 | 4 | — | — | -0.060 [-0.200, 0.060] | -0.063 [-0.177, 0.052] |
| BL-LEAD-8 | 4 | — | — | -0.100 [-0.220, 0.020] | -0.078 [-0.181, 0.022] |
| BL-LEAD-8 | 8 | — | — | -0.060 [-0.200, 0.080] | -0.038 [-0.169, 0.095] |
| BL-1GRPO (A24) | 4 | — | — | -0.020 [-0.200, 0.140] | -0.015 [-0.171, 0.141] |
| BL-1GRPO (A24) | 8 | — | — | -0.020 [-0.180, 0.140] | -0.019 [-0.165, 0.125] |

Arm F stopped during update 2. Its update-8 paired comparison is unavailable.

| Arm | Update | Reader cap cuts | Answerer cap cuts | Unparsable answers |
| --- | ---: | ---: | ---: | ---: |
| BL-MAGRPO | 4 | 46/934 (0.049) | 1/50 (0.020) | 0/50 (0.000) |
| BL-MAGRPO | 8 | 37/947 (0.039) | 2/50 (0.040) | 0/50 (0.000) |
| BL-MAGRPO-8 | 4 | 74/977 (0.076) | 2/51 (0.039) | 0/50 (0.000) |
| BL-MAGRPO-8 | 8 | 101/1026 (0.098) | 2/54 (0.037) | 0/50 (0.000) |
| BL-C3 | 4 | 49/976 (0.050) | 1/50 (0.020) | 0/50 (0.000) |
| BL-DrMAS (content-rejection penalties) | 4 | 8/825 (0.010) | 0/51 (0.000) | 1/50 (0.020) |
| BL-DrMAS (content-rejection penalties) | 8 | 0/800 (0.000) | 0/50 (0.000) | 0/50 (0.000) |
| BL-ATGRPO | 4 | 46/953 (0.048) | 3/51 (0.059) | 0/50 (0.000) |
| BL-ATGRPO | 8 | 61/1075 (0.057) | 2/51 (0.039) | 0/50 (0.000) |
| BL-LEAD | 4 | 46/937 (0.049) | 0/50 (0.000) | 0/50 (0.000) |
| BL-LEAD | 8 | 43/933 (0.046) | 1/50 (0.020) | 0/50 (0.000) |
| L (MaxRL variant) | 4 | 56/967 (0.058) | 1/50 (0.020) | 0/50 (0.000) |
| BL-CCPO (A24) | 4 | 37/1001 (0.037) | 2/52 (0.038) | 0/50 (0.000) |
| BL-CCPO (A24) | 8 | 56/991 (0.057) | 2/53 (0.038) | 0/50 (0.000) |
| BL-SHARP (A24) | 4 | 65/1048 (0.062) | 1/50 (0.020) | 0/50 (0.000) |
| BL-MaxRL (A24) | 4 | 73/986 (0.074) | 1/50 (0.020) | 0/50 (0.000) |
| BL-MaxRL (A24) | 8 | 92/1021 (0.090) | 1/50 (0.020) | 0/50 (0.000) |
| BL-DrMAS-r2 (A24) | 4 | 51/933 (0.055) | 2/50 (0.040) | 0/50 (0.000) |
| BL-DrMAS-r2 (A24) | 8 | 52/965 (0.054) | 2/52 (0.038) | 0/50 (0.000) |
| BL-MAPPO (A24) | 4 | 32/932 (0.034) | 2/50 (0.040) | 0/50 (0.000) |
| BL-MAPPO (A24) | 8 | 27/930 (0.029) | 1/51 (0.020) | 0/50 (0.000) |
| BL-COSAC (A24) | 3 | 40/969 (0.041) | 2/50 (0.040) | 0/50 (0.000) |
| BL-C3-8 | 1 | 36/944 (0.038) | 2/50 (0.040) | 0/50 (0.000) |
| BL-ATGRPO-8 | 4 | 30/949 (0.032) | 1/50 (0.020) | 0/50 (0.000) |
| BL-LEAD-8 | 4 | 58/953 (0.061) | 0/53 (0.000) | 0/50 (0.000) |
| BL-LEAD-8 | 8 | 67/986 (0.068) | 0/53 (0.000) | 0/50 (0.000) |
| BL-1GRPO (A24) | 4 | — | 0/50 (0.000) | 0/50 (0.000) |
| BL-1GRPO (A24) | 8 | — | 1/50 (0.020) | 0/50 (0.000) |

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

## Deviations

| Arm | Stage D mapping |
| --- | --- |
| [BL-MAGRPO](baselines/CARD_BL-MAGRPO.md) | Shared policy and four aligned trajectories replace the paper's task-specific recursive joint tree. |
| [BL-MAGRPO-8](amend/AMENDMENT_22_sync_removal_credit_training.md) | Amendment 22 applies the BL-MAGRPO joint advantage with token-ratio clipping and eight optimizer steps per update. |
| [BL-C3](baselines/CARD_BL-C3.md) | I8⁗ counterfactual continuations replace the fixed two-agent tree. |
| [BL-DrMAS](baselines/CARD_BL-DrMAS.md) | The original mapping counted content rejections and format failures as invalid. Four trajectories replace five. |
| [BL-ATGRPO](baselines/CARD_BL-ATGRPO.md) | I8⁗ selects one path at training time and uses ordinary ungated sampling at evaluation. |
| [BL-LEAD](baselines/CARD_BL-LEAD.md) | The rubric judges reader cards from the pre-wave board and private evidence using the frozen base. |
| [BL-SHARP](baselines/CARD_BL-SHARP.md) | The card validator provides the process signal. Worker masking follows the I8⁗ frontier. |
| [BL-CCPO](baselines/CARD_BL-CCPO.md) | Use per-reader margins and a solo final answerer on an empty board. |
| [BL-COSAC](baselines/CARD_BL-COSAC.md) | Use normalized open-answer bins and one joint adapter update. |
| [BL-MaxRL](baselines/CARD_BL-MaxRL.md) | Use four trajectories and the resulting compute index of three. |
| [L (MaxRL variant)](amend/AMENDMENT_20_board_as_latent_likelihood.md) | Use teacher-forced alias likelihood with the exact final-step expectation (A20, A60). |
| [BL-1GRPO](baselines/CARD_BL-1GRPO.md) | Use the full-evidence one-agent runtime and four completions per task. |
| [BL-MAPPO](baselines/CARD_BL-MAPPO.md) | Use a centralized value head on the shared adapter with question and pre-wave board as state. |
| [BL-DrMAS-r2](baselines/CARD_BL-DrMAS.md) | Under A61, reader penalties apply only to format failures. Four trajectories replace five. |
| [BL-CCPO (A24)](baselines/CARD_BL-CCPO.md) | Use per-reader margins and a solo final answerer on an empty board. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. |
| [BL-SHARP (A24)](baselines/CARD_BL-SHARP.md) | The card validator provides the process signal. Worker masking follows the I8⁗ frontier. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. |
| [BL-MaxRL (A24)](baselines/CARD_BL-MaxRL.md) | Use four trajectories and the resulting compute index of three. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. |
| [BL-DrMAS-r2 (A24)](baselines/CARD_BL-DrMAS.md) | Under A61, reader penalties apply only to format failures. Four trajectories replace five. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. |
| [BL-MAPPO (A24)](baselines/CARD_BL-MAPPO.md) | Use a centralized value head on the shared adapter with question and pre-wave board as state. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. |
| [BL-COSAC (A24)](baselines/CARD_BL-COSAC.md) | Use normalized open-answer bins and one joint adapter update. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. A67 retains COSAC's dual clip at 3 for negative advantages. |
| [BL-C3-8](baselines/CARD_BL-C3.md) | I8⁗ counterfactual continuations replace the fixed two-agent tree. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. Link 2 hit CUDA out of memory during update 2 because an outside job held GPU memory ([A69](ANSWERS.md#a69-q41-the-22-gib-allocation-is-a-live-job-not-a-stale-one-2026-12-03t0220z)). One update completed before the Amendment 24 run closed. Amendment 33 X1 evaluated the saved adapter. |
| [BL-ATGRPO-8](baselines/CARD_BL-ATGRPO.md) | I8⁗ selects one path at training time and uses ordinary ungated sampling at evaluation. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. Link 1 saved update 1 while the outside allocation was active. A shell parse error after the GPU workload interrupted the handoff. The continuation uses the saved checkpoint and the remaining GPU-lock budget. |
| [BL-LEAD-8](baselines/CARD_BL-LEAD.md) | The rubric judges reader cards from the pre-wave board and private evidence using the frozen base. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. |
| [BL-1GRPO (A24)](baselines/CARD_BL-1GRPO.md) | Use the full-evidence one-agent runtime and four completions per task. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. |
