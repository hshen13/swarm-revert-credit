# A13 baseline pilot report

The pilot measured 143,965 of 144,000 GPU-lock seconds (39.990 GPU-hours).

A49 closed the baseline pilot at its current cap. Stage 2B is held because the required small-base P-1 screens and measured R2 projections from P-5 are incomplete.

| Registration | Status |
|---|---|
| P-1 on gemma4_12b, gemma4_26b, gemma4_31b, qwen38 | Not measured. Pilot cap reached. |
| P-2 remaining 42 engine-ladder cells | Not measured. Pilot cap reached. |
| P-2 scaling on gemma4_12b, gemma4_26b, gemma4_31b, qwen38 | Not measured. Pilot cap reached. |
| P-2 shared-prefix fan-out on gemma4_12b, gemma4_26b, gemma4_31b, qwen38 | Not measured. Pilot cap reached. |
| P-4 learning-rate selection | Not measured. Pilot cap reached. |
| P-5 baseline cost | Not measured. Pilot cap reached. |

## P-1 development screens

| Base | Task | Dataset | Seed EM | Seed cut | Eligible | Post cap | Vote samples | Placement |
|---|---|---|---|---|---|---|---|---|
| qwen35_9b | T1 | musique | 39.5% | 0.0% | True | 128 | 103 | a |
| qwen35_9b | T2 | arxivmath_training | 16.5% | 44.5% | True | 2048 | 4 | a |
| qwen35_9b | T4 | apps | 4.5% | 12.5% | False | 512 | 4 | a |

| Base | Dataset | Row | EM | F1 | Parsable | All cuts | Post cuts | Readout cuts | Baseline turn cuts | Mean completion tokens | Checker failures | Gold exclusions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen35_9b | AIME26 | I0 | 59.1% | 59.1% | 63.6% | 40.9% |  | 40.9% |  | 5921.3 | 0 timeout, 0 crash, 0 kill / 22 answers | 0 |
| qwen35_9b | AIME26 | I1-tok | 72.7% | 72.7% | 77.3% | 43.2% |  | 43.2% |  | 24173.1 | 0 timeout, 0 crash, 0 kill / 88 answers | 0 |
| qwen35_9b | AIME26 | I5 | 72.7% | 72.7% | 95.5% | 54.5% | 58.7% | 4.5% |  | 21613.0 | 0 timeout, 0 crash, 0 kill / 22 answers | 0 |
| qwen35_9b | HMMT26 | I0 | 20.0% | 20.0% | 36.0% | 68.0% |  | 68.0% |  | 6815.0 | 0 timeout, 0 crash, 0 kill / 25 answers | 0 |
| qwen35_9b | HMMT26 | I1-tok | 28.0% | 28.0% | 64.0% | 75.0% |  | 75.0% |  | 28253.8 | 0 timeout, 0 crash, 0 kill / 100 answers | 0 |
| qwen35_9b | HMMT26 | I5 | 48.0% | 48.0% | 96.0% | 71.4% | 77.0% | 4.0% |  | 25128.7 | 0 timeout, 0 crash, 0 kill / 25 answers | 0 |
| qwen35_9b | apps | I0-think-long | 2.0% | 2.0% | 89.5% | 16.5% |  | 16.5% |  | 2510.3 |  |  |
| qwen35_9b | apps | I0-think | 1.5% | 1.5% | 85.5% | 18.0% |  | 18.0% |  | 2364.3 |  |  |
| qwen35_9b | apps | I0 | 4.5% | 4.5% | 88.5% | 12.5% |  | 12.5% |  | 1976.0 |  |  |
| qwen35_9b | apps | I1-tok | 3.5% | 3.5% | 95.5% | 11.1% |  | 11.1% |  | 7078.6 |  |  |
| qwen35_9b | apps | I1 | 5.0% | 5.0% | 98.0% | 11.6% |  | 11.6% |  | 23808.2 |  |  |
| qwen35_9b | apps | I2_cap | 1.4% | 1.4% | 86.0% | 25.6% | 25.6% |  | 25.6% | 6539.5 |  |  |
| qwen35_9b | apps | I3_cap | 5.0% | 5.0% | 94.5% | 22.5% |  | 5.0% | 23.8% | 14803.1 |  |  |
| qwen35_9b | apps | I4_cap | 5.5% | 5.5% | 94.0% | 16.0% |  | 6.5% | 20.8% | 4493.3 |  |  |
| qwen35_9b | apps | I5-nc_a | 2.5% | 2.5% | 94.0% | 80.0% | 86.2% | 5.5% |  | 7357.0 |  |  |
| qwen35_9b | apps | I5_a | 1.5% | 1.5% | 94.5% | 82.1% | 88.5% | 5.5% |  | 7235.9 |  |  |
| qwen35_9b | apps_intro | I0 | 0.0% | 0.0% | 96.0% | 4.0% |  | 4.0% |  | 988.4 |  |  |
| qwen35_9b | arxivmath_0126 | I0 | 8.7% | 8.7% | 60.9% | 73.9% |  | 73.9% |  | 7487.9 | 0 timeout, 0 crash, 0 kill / 23 answers | 0 |
| qwen35_9b | arxivmath_0126 | I1-tok | 26.1% | 26.1% | 87.0% | 65.2% |  | 65.2% |  | 30466.1 | 0 timeout, 0 crash, 0 kill / 92 answers | 0 |
| qwen35_9b | arxivmath_0126 | I5 | 26.1% | 26.1% | 100.0% | 76.3% | 82.6% | 0.0% |  | 24210.1 | 0 timeout, 0 crash, 0 kill / 23 answers | 0 |
| qwen35_9b | arxivmath_0226 | I0 | 15.6% | 15.6% | 56.2% | 65.6% |  | 65.6% |  | 7208.0 | 0 timeout, 0 crash, 0 kill / 32 answers | 0 |
| qwen35_9b | arxivmath_0226 | I1-tok | 18.8% | 18.8% | 75.0% | 59.4% |  | 59.4% |  | 27468.8 | 0 timeout, 0 crash, 0 kill / 128 answers | 0 |
| qwen35_9b | arxivmath_0226 | I5 | 25.0% | 25.0% | 100.0% | 68.0% | 73.7% | 0.0% |  | 22532.1 | 0 timeout, 0 crash, 0 kill / 32 answers | 0 |
| qwen35_9b | arxivmath_0326 | I0 | 6.7% | 6.7% | 66.7% | 66.7% |  | 66.7% |  | 7373.5 | 0 timeout, 0 crash, 0 kill / 30 answers | 0 |
| qwen35_9b | arxivmath_0326 | I1-tok | 3.3% | 3.3% | 80.0% | 54.2% |  | 54.2% |  | 25406.0 | 0 timeout, 0 crash, 0 kill / 120 answers | 0 |
| qwen35_9b | arxivmath_0326 | I5 | 30.0% | 30.0% | 100.0% | 69.0% | 74.4% | 3.3% |  | 23233.9 | 0 timeout, 0 crash, 0 kill / 30 answers | 0 |
| qwen35_9b | arxivmath_0426 | I0 | 7.5% | 7.5% | 62.5% | 52.5% |  | 52.5% |  | 6399.1 | 0 timeout, 0 crash, 0 kill / 40 answers | 0 |
| qwen35_9b | arxivmath_0426 | I1-tok | 7.5% | 7.5% | 92.5% | 50.6% |  | 50.6% |  | 24816.8 | 0 timeout, 0 crash, 0 kill / 160 answers | 0 |
| qwen35_9b | arxivmath_0426 | I5 | 20.0% | 20.0% | 100.0% | 64.8% | 69.8% | 5.0% |  | 22344.5 | 0 timeout, 0 crash, 0 kill / 40 answers | 0 |
| qwen35_9b | arxivmath_0526 | I0 | 17.5% | 17.5% | 57.5% | 50.0% |  | 50.0% |  | 6583.4 | 0 timeout, 0 crash, 0 kill / 40 answers | 0 |
| qwen35_9b | arxivmath_0526 | I1-tok | 20.0% | 20.0% | 75.0% | 56.9% |  | 56.9% |  | 26822.0 | 0 timeout, 0 crash, 0 kill / 160 answers | 0 |
| qwen35_9b | arxivmath_0526 | I5 | 25.0% | 25.0% | 100.0% | 66.3% | 71.9% | 0.0% |  | 22337.2 | 0 timeout, 0 crash, 0 kill / 40 answers | 0 |
| qwen35_9b | arxivmath_0626 | I0 | 12.5% | 12.5% | 50.0% | 62.5% |  | 62.5% |  | 7311.4 | 0 timeout, 0 crash, 0 kill / 48 answers | 0 |
| qwen35_9b | arxivmath_0626 | I1-tok | 6.2% | 6.2% | 60.4% | 74.0% |  | 74.0% |  | 29616.7 | 0 timeout, 0 crash, 0 kill / 192 answers | 0 |
| qwen35_9b | arxivmath_0626 | I5 | 8.3% | 8.3% | 93.8% | 72.4% | 78.1% | 4.2% |  | 23341.0 | 1 timeout, 0 crash, 0 kill / 48 answers | 0 |
| qwen35_9b | arxivmath_0826 | I0 | 1.8% | 1.8% | 41.1% | 83.9% |  | 83.9% |  | 7820.5 | 0 timeout, 0 crash, 0 kill / 56 answers | 1 |
| qwen35_9b | arxivmath_0826 | I1-tok | 1.8% | 1.8% | 71.4% | 81.7% |  | 81.7% |  | 31401.8 | 0 timeout, 0 crash, 0 kill / 224 answers | 1 |
| qwen35_9b | arxivmath_0826 | I5 | 0.0% | 0.0% | 94.6% | 74.0% | 80.1% | 1.8% |  | 23678.6 | 0 timeout, 0 crash, 0 kill / 56 answers | 1 |
| qwen35_9b | arxivmath_0926 | I0 | 3.8% | 3.8% | 37.7% | 71.7% |  | 71.7% |  | 7625.2 | 0 timeout, 0 crash, 0 kill / 53 answers | 0 |
| qwen35_9b | arxivmath_0926 | I1-tok | 0.0% | 0.0% | 84.9% | 73.1% |  | 73.1% |  | 30398.1 | 0 timeout, 0 crash, 0 kill / 212 answers | 0 |
| qwen35_9b | arxivmath_0926 | I5 | 0.0% | 0.0% | 98.1% | 74.0% | 80.2% | 0.0% |  | 23738.5 | 0 timeout, 0 crash, 0 kill / 53 answers | 0 |
| qwen35_9b | arxivmath_training | I0-think-long | 0.0% | 0.0% | 0.5% | 100.0% |  | 100.0% |  | 8192.0 | 0 timeout, 0 crash, 0 kill / 200 answers | 0 |
| qwen35_9b | arxivmath_training | I0-think | 3.0% | 3.0% | 9.0% | 92.5% |  | 92.5% |  | 21011.1 | 0 timeout, 0 crash, 0 kill / 200 answers | 0 |
| qwen35_9b | arxivmath_training | I0 | 16.5% | 16.5% | 71.5% | 44.5% |  | 44.5% |  | 5969.6 | 0 timeout, 0 crash, 0 kill / 200 answers | 0 |
| qwen35_9b | arxivmath_training | I1-tok | 21.0% | 21.0% | 89.0% | 45.9% |  | 45.9% |  | 23739.5 | 2 timeout, 0 crash, 0 kill / 800 answers | 0 |
| qwen35_9b | arxivmath_training | I1 | 23.0% | 23.0% | 96.0% | 45.7% |  | 45.7% |  | 78064.8 | 1 timeout, 0 crash, 0 kill / 200 answers | 0 |
| qwen35_9b | arxivmath_training | I3_cap | 17.5% | 17.5% | 97.5% | 49.5% |  | 3.5% | 54.3% | 16357.0 | 0 timeout, 0 crash, 0 kill / 200 answers | 0 |
| qwen35_9b | arxivmath_training | I4_cap | 18.0% | 18.0% | 97.0% | 24.5% |  | 3.0% | 35.2% | 5950.9 | 1 timeout, 0 crash, 0 kill / 200 answers | 0 |
| qwen35_9b | arxivmath_training | I5-nc_a | 19.5% | 19.5% | 97.5% | 77.2% | 83.4% | 2.5% |  | 24592.0 | 1 timeout, 0 crash, 0 kill / 200 answers | 0 |
| qwen35_9b | arxivmath_training | I5_a | 21.0% | 21.0% | 99.0% | 60.4% | 65.4% | 0.5% |  | 21240.3 | 0 timeout, 0 crash, 0 kill / 200 answers | 0 |
| qwen35_9b | musique | I0-share | 12.6% | 18.0% | 98.6% | 3.0% |  | 3.0% |  | 127.8 |  |  |
| qwen35_9b | musique | I0-think-long | 62.0% | 71.5% | 91.0% | 10.0% |  | 10.0% |  | 3925.8 |  |  |
| qwen35_9b | musique | I0-think | 14.5% | 16.9% | 20.0% | 83.5% |  | 83.5% |  | 1107.3 |  |  |
| qwen35_9b | musique | I0 | 39.5% | 49.3% | 100.0% | 0.0% |  | 0.0% |  | 11.4 |  |  |
| qwen35_9b | musique | I1-tok | 45.5% | 54.3% | 100.0% | 0.3% |  | 0.3% |  | 1106.8 |  |  |
| qwen35_9b | musique | I1 | 43.0% | 51.7% | 100.0% | 0.3% |  | 0.3% |  | 139.1 |  |  |
| qwen35_9b | musique | I2_cap | 17.8% | 25.4% | 100.0% | 3.8% | 3.8% |  | 3.8% | 446.5 |  |  |
| qwen35_9b | musique | I3_cap | 25.5% | 32.6% | 99.5% | 6.4% |  | 0.5% | 6.9% | 8035.7 |  |  |
| qwen35_9b | musique | I4_cap | 22.5% | 31.3% | 99.5% | 2.5% |  | 0.5% | 3.5% | 1869.0 |  |  |
| qwen35_9b | musique | I5-nc_a | 28.0% | 35.3% | 100.0% | 2.3% | 2.5% | 0.0% |  | 1173.4 |  |  |
| qwen35_9b | musique | I5-nc_b | 22.5% | 30.7% | 100.0% | 3.2% | 3.4% | 1.0% |  | 1201.1 |  |  |
| qwen35_9b | musique | I5_a | 35.0% | 43.7% | 100.0% | 2.6% | 2.8% | 0.0% |  | 1172.9 |  |  |
| qwen35_9b | musique | I5_b | 23.0% | 31.9% | 100.0% | 3.5% | 3.8% | 0.0% |  | 1225.5 |  |  |
| qwen35_9b | smallmath | I0 | 55.8% | 55.8% | 66.3% | 42.7% |  | 42.7% |  | 4675.9 | 0 timeout, 0 crash, 0 kill / 600 answers | 0 |
| qwen35_9b | smallmath | I1-tok | 62.2% | 62.2% | 78.7% | 41.5% |  | 41.5% |  | 18705.8 | 0 timeout, 0 crash, 0 kill / 2400 answers | 0 |
| qwen35_9b | smallmath | I5 | 59.5% | 59.5% | 96.7% | 46.4% | 49.9% | 3.7% |  | 19406.2 | 0 timeout, 0 crash, 0 kill / 600 answers | 0 |

| Base | Test group | Structure | Problems | EM | Parsable | Checker failures | Gold exclusions |
|---|---|---|---|---|---|---|---|
| qwen35_9b | ArXivMath pooled | I0 | 322 | 8.7% | 51.9% | 0 timeout, 0 crash, 0 kill / 322 answers | 1 |
| qwen35_9b | ArXivMath after release month | I0 | 237 | 8.0% | 48.5% | 0 timeout, 0 crash, 0 kill / 237 answers | 1 |
| qwen35_9b | SmallMath level 1 | I0 | 100 | 100.0% | 100.0% | 0 timeout, 0 crash, 0 kill / 100 answers | 0 |
| qwen35_9b | SmallMath level 2 | I0 | 100 | 97.0% | 98.0% | 0 timeout, 0 crash, 0 kill / 100 answers | 0 |
| qwen35_9b | SmallMath level 3 | I0 | 100 | 88.0% | 93.0% | 0 timeout, 0 crash, 0 kill / 100 answers | 0 |
| qwen35_9b | SmallMath level 4 | I0 | 100 | 42.0% | 57.0% | 0 timeout, 0 crash, 0 kill / 100 answers | 0 |
| qwen35_9b | SmallMath level 5 | I0 | 100 | 5.0% | 20.0% | 0 timeout, 0 crash, 0 kill / 100 answers | 0 |
| qwen35_9b | SmallMath level 6 | I0 | 100 | 3.0% | 30.0% | 0 timeout, 0 crash, 0 kill / 100 answers | 0 |
| qwen35_9b | ArXivMath pooled | I1-tok | 322 | 8.7% | 77.3% | 0 timeout, 0 crash, 0 kill / 1288 answers | 1 |
| qwen35_9b | ArXivMath after release month | I1-tok | 237 | 6.3% | 76.4% | 0 timeout, 0 crash, 0 kill / 948 answers | 1 |
| qwen35_9b | SmallMath level 1 | I1-tok | 100 | 100.0% | 100.0% | 0 timeout, 0 crash, 0 kill / 400 answers | 0 |
| qwen35_9b | SmallMath level 2 | I1-tok | 100 | 100.0% | 100.0% | 0 timeout, 0 crash, 0 kill / 400 answers | 0 |
| qwen35_9b | SmallMath level 3 | I1-tok | 100 | 93.0% | 95.0% | 0 timeout, 0 crash, 0 kill / 400 answers | 0 |
| qwen35_9b | SmallMath level 4 | I1-tok | 100 | 64.0% | 83.0% | 0 timeout, 0 crash, 0 kill / 400 answers | 0 |
| qwen35_9b | SmallMath level 5 | I1-tok | 100 | 15.0% | 45.0% | 0 timeout, 0 crash, 0 kill / 400 answers | 0 |
| qwen35_9b | SmallMath level 6 | I1-tok | 100 | 1.0% | 49.0% | 0 timeout, 0 crash, 0 kill / 400 answers | 0 |
| qwen35_9b | ArXivMath pooled | I5 | 322 | 14.0% | 97.8% | 1 timeout, 0 crash, 0 kill / 322 answers | 1 |
| qwen35_9b | ArXivMath after release month | I5 | 237 | 9.3% | 97.0% | 1 timeout, 0 crash, 0 kill / 237 answers | 1 |
| qwen35_9b | SmallMath level 1 | I5 | 100 | 92.0% | 100.0% | 0 timeout, 0 crash, 0 kill / 100 answers | 0 |
| qwen35_9b | SmallMath level 2 | I5 | 100 | 99.0% | 100.0% | 0 timeout, 0 crash, 0 kill / 100 answers | 0 |
| qwen35_9b | SmallMath level 3 | I5 | 100 | 88.0% | 100.0% | 0 timeout, 0 crash, 0 kill / 100 answers | 0 |
| qwen35_9b | SmallMath level 4 | I5 | 100 | 62.0% | 98.0% | 0 timeout, 0 crash, 0 kill / 100 answers | 0 |
| qwen35_9b | SmallMath level 5 | I5 | 100 | 11.0% | 91.0% | 0 timeout, 0 crash, 0 kill / 100 answers | 0 |
| qwen35_9b | SmallMath level 6 | I5 | 100 | 5.0% | 91.0% | 0 timeout, 0 crash, 0 kill / 100 answers | 0 |

## Math exact match on token-matched vote misses

The subset contains problems for which every saved I1-tok sample was incorrect. Intervals use 10,000 problem-level resamples shared across arms within each row.

| Base | Test group | Scorable problems | Vote misses | I0 EM | I1-tok EM | I5 EM | I5 − I0 (percentage points) |
|---|---|---:|---:|---|---|---|---|
| qwen35_9b | arxivmath_0126 | 23 | 17 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 5.9% [0.0%, 17.6%] | +5.9 [+0.0, +17.6] |
| qwen35_9b | arxivmath_0226 | 32 | 26 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 11.5% [0.0%, 26.9%] | +11.5 [+0.0, +26.9] |
| qwen35_9b | arxivmath_0326 | 30 | 25 | 4.0% [0.0%, 12.0%] | 0.0% [0.0%, 0.0%] | 24.0% [8.0%, 40.0%] | +20.0 [+4.0, +36.0] |
| qwen35_9b | arxivmath_0426 | 40 | 34 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 8.8% [0.0%, 17.6%] | +8.8 [+0.0, +17.6] |
| qwen35_9b | arxivmath_0526 | 40 | 28 | 3.6% [0.0%, 10.7%] | 0.0% [0.0%, 0.0%] | 7.1% [0.0%, 17.9%] | +3.6 [-7.1, +14.3] |
| qwen35_9b | arxivmath_0626 | 48 | 43 | 7.0% [0.0%, 16.3%] | 0.0% [0.0%, 0.0%] | 4.7% [0.0%, 11.6%] | -2.3 [-9.3, +4.7] |
| qwen35_9b | arxivmath_0826 | 56 | 55 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | +0.0 [+0.0, +0.0] |
| qwen35_9b | arxivmath_0926 | 53 | 53 | 3.8% [0.0%, 9.4%] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | -3.8 [-9.4, +0.0] |
| qwen35_9b | AIME26 | 22 | 6 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 16.7% [0.0%, 50.0%] | +16.7 [+0.0, +50.0] |
| qwen35_9b | HMMT26 | 25 | 16 | 12.5% [0.0%, 31.2%] | 0.0% [0.0%, 0.0%] | 25.0% [6.2%, 50.0%] | +12.5 [-12.5, +37.5] |
| qwen35_9b | smallmath | 600 | 212 | 2.8% [0.9%, 5.2%] | 0.0% [0.0%, 0.0%] | 8.5% [4.7%, 12.3%] | +5.7 [+2.4, +9.4] |
| qwen35_9b | ArXivMath pooled | 322 | 281 | 2.5% [0.7%, 4.3%] | 0.0% [0.0%, 0.0%] | 6.0% [3.6%, 8.9%] | +3.6 [+0.7, +6.8] |
| qwen35_9b | ArXivMath after release month | 237 | 213 | 2.8% [0.9%, 5.2%] | 0.0% [0.0%, 0.0%] | 3.3% [0.9%, 6.1%] | +0.5 [-2.8, +3.8] |
| qwen35_9b | SmallMath level 1 | 100 | 0 | — | — | — | — |
| qwen35_9b | SmallMath level 2 | 100 | 0 | — | — | — | — |
| qwen35_9b | SmallMath level 3 | 100 | 6 | 33.3% [0.0%, 66.7%] | 0.0% [0.0%, 0.0%] | 50.0% [16.7%, 83.3%] | +16.7 [+0.0, +50.0] |
| qwen35_9b | SmallMath level 4 | 100 | 27 | 7.4% [0.0%, 18.5%] | 0.0% [0.0%, 0.0%] | 14.8% [3.7%, 29.6%] | +7.4 [-7.4, +22.2] |
| qwen35_9b | SmallMath level 5 | 100 | 83 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 8.4% [2.4%, 14.5%] | +8.4 [+2.4, +14.5] |
| qwen35_9b | SmallMath level 6 | 100 | 96 | 2.1% [0.0%, 5.2%] | 0.0% [0.0%, 0.0%] | 4.2% [1.0%, 8.3%] | +2.1 [-2.1, +6.2] |

| Cap trial above the A16 threshold | Checker failures and A24 ruling |
|---|---|
| [I2_cap_post256_final8192.json](results/pilot/seed/qwen35_9b/arxivmath_training/cap_trials/I2_cap_post256_final8192.json) | 8 timeout, 0 crash, 0 kill / 427 answers (A24 held, top three account for 4: `arxivmath_training:2401.08432:1735` (2), `arxivmath_training:1804.00598:146` (1), `arxivmath_training:2110.01267:684` (1)) |

## A18 MathArena gold exclusions

The checker pin was kept at `d98156fa67822629b7554faabeeea5682f4ad0ca`. The frozen [exclusion list](plan/matharena_gold_exclusions.json) has SHA-256 `d023b0f2bbd65f76caf3dae1b3502b16c07d45fd842fb24bada10bd9a487bb84`.

| Dataset / split | Original | Gold exclusions | Used | Status |
|---|---:|---:|---:|---|
| arxivmath_0126/test | 23 | 0 | 23 | Scorable |
| arxivmath_0226/test | 32 | 0 | 32 | Scorable |
| arxivmath_0326/test | 30 | 0 | 30 | Scorable |
| arxivmath_0426/test | 40 | 0 | 40 | Scorable |
| arxivmath_0526/test | 40 | 0 | 40 | Scorable |
| arxivmath_0626/test | 48 | 0 | 48 | Scorable |
| arxivmath_0826/test | 57 | 1 | 56 | Scorable |
| arxivmath_0926/test | 53 | 0 | 53 | Scorable |
| arxivmath_1026/test | 47 | 28 | 0 | Not scorable with the pinned checker |
| AIME26/test | 22 | 0 | 22 | Scorable |
| HMMT26/test | 25 | 0 | 25 | Scorable |
| smallmath/test | 600 | 0 | 600 | Scorable |
| AIME26/smoke | 8 | 0 | 8 | Scorable |
| HMMT26/smoke | 8 | 0 | 8 | Scorable |
| arxivmath_training/dev | 200 | 0 | 200 | Scorable |
| arxivmath_training/train | 2405 | 1 | 2404 | Scorable |

## MathArena checker failures by problem

| Problem ID | Checker failures | Distinct rows | Row counts |
|---|---:|---:|---|
| `arxivmath_0626:6` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_0626/I5.json` (1) |
| `arxivmath_training:1804.00598:146` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I2_cap.json` (1) |
| `arxivmath_training:2101.01717:351` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I2_cap.json` (1) |
| `arxivmath_training:2101.05092:361` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I4_cap.json` (1) |
| `arxivmath_training:2107.01204:570` | 4 | 3 | `results/pilot/seed/qwen35_9b/arxivmath_training/I3_cap.json` (2), `results/pilot/seed/qwen35_9b/arxivmath_training/I5-nc_a.json` (1), `results/pilot/seed/qwen35_9b/arxivmath_training/I1-tok.json` (1) |
| `arxivmath_training:2110.01267:684` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I2_cap.json` (1) |
| `arxivmath_training:2205.07371:966` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I1.json` (1) |
| `arxivmath_training:2303.11503:1365` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I4_cap.json` (1) |
| `arxivmath_training:2307.03066:1489` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I2_cap.json` (1) |
| `arxivmath_training:2308.07568:1539` | 1 | 1 | `results/smoke_v2/training/T2/update_1/rollout.json` (1) |
| `arxivmath_training:2310.01591:1614` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I2_cap.json` (1) |
| `arxivmath_training:2401.08432:1735` | 5 | 2 | `results/smoke/inference/qwen35_9b/qualified/arxivmath_training_I2.json` (3), `results/pilot/seed/qwen35_9b/arxivmath_training/I2_cap.json` (2) |
| `arxivmath_training:2401.12676:1744` | 2 | 2 | `results/smoke/inference/qwen35_9b/qualified/arxivmath_training_I2.json` (1), `results/pilot/seed/qwen35_9b/arxivmath_training/I2_cap.json` (1) |
| `arxivmath_training:2406.10975:1925` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I2_cap.json` (1) |
| `arxivmath_training:2505.19172:2295` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I2_cap.json` (1) |
| `arxivmath_training:2509.06567:2448` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I4_cap.json` (1) |
| `arxivmath_training:2509.09319:2459` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I1-tok.json` (1) |
| `arxivmath_training:2510.05816:2507` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I2_cap.json` (1) |
| `arxivmath_training:2512.14275:2583` | 2 | 2 | `results/pilot/seed/qwen35_9b/arxivmath_training/I2_cap.json` (1), `results/pilot/seed/qwen35_9b/arxivmath_training/I5_a.json` (1) |
| `arxivmath_training:2512.15356:2586` | 1 | 1 | `results/pilot/seed/qwen35_9b/arxivmath_training/I2_cap.json` (1) |

## P-2 engine ladder

| Base | Structure | Engine | Median completion tokens/s | Range |
|---|---|---|---|---|

0 of 42 registered ladder cells have all three repeats.
qwen35_9b I2/E0 timed out. [Job log](logs/pilot_ladder_qwen35_9b_I2_E0.log)

## P-2 I5 context-length scaling under E4

Measured BF16 bandwidth was 1.545 TB/s and matmul throughput was 296.4 TFLOP/s. Each throughput and speedup reports the median and range of three repeats. Speedup divides each repeat by its matched N=1 E4 repeat at the same board length.

qwen35_9b used 8,953,803,264 total parameters, 17.908 GB of weights and 32,768 KV bytes/token. Its 1,024-token single-stream decode rate was 86.0 tok/s [86.0, 86.1].

| Board target (tokens) | Median reader prompt (tokens) | N | Completion tok/s [range] | Speedup [range] | Bound weights | Bandwidth bound (tok/s) | Compute bound (tok/s) |
|---:|---:|---:|---:|---:|---|---:|---:|
| 1,024 | 1,124 | 1 | 79.0 [78.5, 82.0] | 1.00× [1.00, 1.00] | total | 86.1 | 16552.1 |
| 1,024 | 1,124 | 2 | 106.6 [102.6, 108.3] | 1.31× [1.30, 1.37] | total | 171.9 | 16552.1 |
| 1,024 | 1,124 | 4 | 162.2 [114.3, 170.4] | 1.98× [1.46, 2.16] | total | 342.3 | 16552.1 |
| 1,024 | 1,124 | 8 | 263.4 [235.4, 268.3] | 3.34× [2.87, 3.42] | total | 679.1 | 16552.1 |
| 1,024 | 1,124 | 16 | 430.2 [371.6, 447.9] | 5.25× [4.74, 5.67] | total | 1336.6 | 16552.1 |
| 1,024 | 1,124 | 32 | 751.4 [690.6, 754.0] | 9.20× [8.80, 9.51] | total | 2590.6 | 16552.1 |
| 1,024 | 1,124 | 64 | 1013.8 [965.9, 1165.8] | 12.37× [12.31, 14.76] | total | 4879.9 | 16552.1 |
| 4,096 | 4,195 | 1 | 59.8 [59.4, 61.0] | 1.00× [1.00, 1.00] | total | 85.6 | 16552.1 |
| 4,096 | 4,195 | 2 | 85.1 [80.6, 86.5] | 1.39× [1.36, 1.45] | total | 170.0 | 16552.1 |
| 4,096 | 4,195 | 4 | 125.9 [125.6, 126.7] | 2.10× [2.08, 2.12] | total | 334.9 | 16552.1 |
| 4,096 | 4,195 | 8 | 199.3 [192.1, 204.2] | 3.27× [3.21, 3.44] | total | 650.3 | 16552.1 |
| 4,096 | 4,195 | 16 | 322.8 [321.7, 332.5] | 5.44× [5.27, 5.56] | total | 1229.5 | 16552.1 |
| 4,096 | 4,195 | 32 | 514.4 [505.1, 527.4] | 8.64× [8.44, 8.66] | total | 2216.6 | 16552.1 |
| 4,096 | 4,195 | 64 | 745.1 [736.1, 751.7] | 12.46× [12.06, 12.66] | total | 3703.0 | 16552.1 |
| 16,384 | 16,478 | 1 | 42.0 [40.8, 46.5] | 1.00× [1.00, 1.00] | total | 83.8 | 16552.1 |
| 16,384 | 16,478 | 2 | 59.1 [55.5, 59.7] | 1.36× [1.28, 1.41] | total | 162.8 | 16552.1 |
| 16,384 | 16,478 | 4 | 75.9 [72.5, 87.3] | 1.80× [1.56, 2.14] | total | 308.0 | 16552.1 |
| 16,384 | 16,478 | 8 | 125.8 [124.5, 127.3] | 3.03× [2.71, 3.05] | total | 556.1 | 16552.1 |
| 16,384 | 16,478 | 16 | 185.2 [181.3, 185.8] | 4.42× [3.98, 4.45] | total | 931.3 | 16552.1 |
| 16,384 | 16,478 | 32 | 325.1 [325.0, 326.2] | 7.73× [6.99, 8.00] | total | 1405.2 | 16552.1 |
| 16,384 | 16,478 | 64 | 519.0 [517.8, 528.4] | 12.35× [11.37, 12.70] | total | 1884.9 | 16552.1 |

## P-2 shared-prefix fan-out

Wall time includes the warm-up request in the primed runs. Cache counts are per fan-out request.

| Base | N | Prefix tokens | Cold seconds [range] | Primed seconds [range] | Cold cached tokens | Primed cached tokens | Selected |
|---|---:|---:|---:|---:|---:|---:|---|
| qwen35_9b | 1 | 1,024 | 0.467 [0.463, 0.468] | 0.518 [0.518, 0.518] | 0.0 | 528.0 | cold |
| qwen35_9b | 2 | 1,024 | 0.500 [0.498, 0.500] | 0.565 [0.564, 0.565] | 264.0 | 528.0 | cold |
| qwen35_9b | 4 | 1,024 | 0.587 [0.583, 0.588] | 0.647 [0.646, 0.650] | 396.0 | 528.0 | cold |
| qwen35_9b | 8 | 1,024 | 0.750 [0.749, 0.752] | 0.814 [0.812, 0.815] | 462.0 | 528.0 | cold |
| qwen35_9b | 16 | 1,024 | 1.062 [1.057, 1.067] | 1.126 [1.123, 1.126] | 495.0 | 528.0 | cold |
| qwen35_9b | 32 | 1,024 | 1.710 [1.696, 1.712] | 1.774 [1.774, 1.778] | 511.5 | 528.0 | cold |
| qwen35_9b | 64 | 1,024 | 2.987 [2.981, 3.007] | 3.044 [3.044, 3.047] | 519.8 | 528.0 | cold |

## P-4 learning rate

| Rate | Development EM before | Development EM after | Counted GPU hours |
|---|---|---|---|

## P-5 baseline cost

| Base | Task | Arm | Episodes | Generation s | Judge s | Rerun s | Training s | Loading s | Signal actions/GPU-h | Training peak GB | Serving GPU GB | Projected equal hours |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
