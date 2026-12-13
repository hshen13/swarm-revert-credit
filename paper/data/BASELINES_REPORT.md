# Amendment 19 — published baseline methods

Metrics use the same 50 development tasks and paired 95% problem-cluster bootstrap intervals. Training GPU seconds are cumulative through the update shown. Each arm has a cap of 14,400 GPU-lock seconds. The lock column counts closed holds. Amendment 19 uses 1 optimizer step per update (8 in total for a full run). Amendment 22 BL-MAGRPO-8 uses 8 optimizer steps per update (64 in total for a full run). The table shows cumulative steps through the displayed update. Amendment 24 also uses eight steps per update. A19 rows skipped under A62 are historical. The interrupted BL-SHARP link is excluded from the A24 restart.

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
| BL-MaxRL (A24) | Pending | 8 / 0 | — | — | — | — | — | — | — | — |
| BL-DrMAS-r2 (A24) | Pending | 8 / 0 | — | — | — | — | — | — | — | — |
| BL-MAPPO (A24) | Pending | 8 / 0 | — | — | — | — | — | — | — | — |
| BL-COSAC (A24) | Pending | 8 / 0 | — | — | — | — | — | — | — | — |
| BL-C3-8 | Pending | 8 / 0 | — | — | — | — | — | — | — | — |
| BL-ATGRPO-8 | Pending | 8 / 0 | — | — | — | — | — | — | — | — |
| BL-LEAD-8 | Pending | 8 / 0 | — | — | — | — | — | — | — | — |
| BL-1GRPO (A24) | Pending | 8 / 0 | — | — | — | — | — | — | — | — |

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
| [BL-C3-8](baselines/CARD_BL-C3.md) | I8⁗ counterfactual continuations replace the fixed two-agent tree. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. |
| [BL-ATGRPO-8](baselines/CARD_BL-ATGRPO.md) | I8⁗ selects one path at training time and uses ordinary ungated sampling at evaluation. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. |
| [BL-LEAD-8](baselines/CARD_BL-LEAD.md) | The rubric judges reader cards from the pre-wave board and private evidence using the frozen base. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. |
| [BL-1GRPO (A24)](baselines/CARD_BL-1GRPO.md) | Use the full-evidence one-agent runtime and four completions per task. Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping. |
