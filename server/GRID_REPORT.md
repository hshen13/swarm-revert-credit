# Amendment 27 generalization grid

## CPU preparation

| Benchmark | Training tasks | Development | Held out | Paragraphs or documents per reader |
|---|---:|---:|---:|---|
| HotpotQA distractor | 128 | 50 | 300 | Readers 1–10 receive one paragraph each. Readers 11–16 receive empty hands. |
| BrowseComp-Plus | — | — | 168 | All 16 readers receive two documents each. |

HotpotQA follows the Amendment 22 task schedule in manifest order. Stage D retains all 16 wave-1 reader calls. Supporting-fact titles label woken holders at evaluation only. Q44 starts every HotpotQA training rollout with an empty board. [HotpotQA manifest](plan/a27_hotpot.json)

The Qwen3.8-27B prompt preflight rendered Stage D reader, final-answerer and single-agent reference prompts on representative rows from all three benchmarks and on the MuSiQue fit-smoke cohort. The full CPU suite passed 161 tests, including byte-for-byte MuSiQue replay against two saved Amendment 22 S updates. [Prompt counts](results/a27/qwen38_prompts.json) · [CPU test log](logs/a27_cpu_tests.log)

## BrowseComp-Plus retrieval

| Queries | BM25 depth | Mean per-query evidence recall | Evidence documents retrieved | Queries with any evidence | Queries with all evidence |
|---:|---:|---:|---:|---:|---:|
| 168 | 32 | 6.80% | 61/1043 | 49/168 | 1/168 |

The sample used seed 0 after sorting the 830 query IDs numerically. Retrieval used the raw query text against the existing SQLite FTS5 BM25 index. Recall uses the dataset's `evidence_docs` field. [Frozen query sample](plan/a27_browsecomp_plus.json) · [Per-query retrieval recall](results/a27/browsecomp_recall.json)

## Larger-base fit smokes

| Base | Status | Peak GPU GiB | Update seconds | GPU-lock seconds | Adapter changes log-probabilities | A42 mean gap (nats) |
|---|---|---:|---:|---:|---|---:|
| qwen38 | passed | 77.36 | 539.2 | 818 | Yes | 0.0153 |

Each fit smoke uses the first eight S tasks, four rollouts per task and eight optimizer steps. The update time includes rollouts, board scoring, old-policy scoring and the optimizer steps. Peak GPU memory is sampled with NVML every 50 ms. vLLM runs at a 0.90 memory fraction, with the trainer loaded in a separate phase. Training uses gradient checkpointing and one sequence per replay microbatch. The A42 check compares 64 saved reader completions at temperature 1.

An earlier qwen38 attempt stopped with `AttributeError: 'Qwen3_5Config' object has no attribute 'vocab_size'`.
An earlier qwen38 attempt stopped with `RuntimeError: No CUDA GPUs are available`.

## Amendment 33 X3 · HotpotQA on Qwen3.5-9B

GPU lock time was 16.417 hours. All training rollouts started with an empty board. HotpotQA uses the Qwen3.5-9B Table 1 settings. The long-thinking H300 row covers its first 100 questions. Paired comparisons use its matched subset.

| Checkpoint | dev50 EM / F1 | H300 EM / F1 | H300 ΔEM vs untrained | H300 ΔEM vs CCPO | H300 mean s | H300 tokens/task | H300 wave-1 EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| S u8 | 0.620 / 0.736 | 0.500 / 0.652 | +0.047 [-0.003, +0.097] | +0.030 [-0.017, +0.077] | 2.533 | 168.2 | 0.480 |
| BL-CCPO u6 | 0.620 / 0.717 | 0.470 / 0.606 | +0.017 [-0.037, +0.073] | +0.000 [+0.000, +0.000] | 2.477 | 201.3 | 0.457 |
| BL-MAGRPO-8 u8 | 0.580 / 0.663 | 0.503 / 0.643 | +0.050 [+0.000, +0.100] | +0.033 [+0.000, +0.070] | 2.613 | 204.0 | 0.483 |
| BL-SHARP u5 | 0.620 / 0.717 | 0.520 / 0.683 | +0.067 [+0.017, +0.120] | +0.050 [+0.007, +0.093] | 2.288 | 233.0 | 0.513 |
| BL-MaxRL u8 | 0.580 / 0.692 | 0.500 / 0.642 | +0.047 [-0.003, +0.097] | +0.030 [-0.003, +0.063] | 2.703 | 196.7 | 0.487 |
| D0′ (a′) | 0.540 / 0.629 | 0.453 / 0.595 | +0.000 [+0.000, +0.000] | -0.017 [-0.073, +0.037] | 1.766 | 194.1 | 0.437 |
| direct | 0.640 / 0.758 | 0.517 / 0.691 | +0.063 [+0.010, +0.117] | +0.047 [-0.010, +0.100] | 0.352 | 7.2 | — |
| default-thinking | 0.680 / 0.814 | 0.577 / 0.730 | +0.123 [+0.070, +0.177] | +0.107 [+0.053, +0.160] | 4.041 | 226.9 | — |
| long-thinking | 0.680 / 0.832 | 0.590 / 0.731 | +0.080 [+0.000, +0.160] | +0.050 [-0.030, +0.140] | 82.583 | 1851.5 | — |

Results by question type. A woken holder is a triggered reader with a supporting-fact title in its hand. An exact output is a `VALUE` matching the normalized final answer.

| Checkpoint | Split | Bridge EM / F1 | Bridge exact / woken | Comparison EM / F1 | Comparison exact / woken |
|---|---|---:|---:|---:|---:|
| S | dev50 | 0.643 / 0.769 (n=42) | 18/54 (0.333) | 0.500 / 0.562 (n=8) | 0/9 (0.000) |
| S | H300 | 0.485 / 0.654 (n=235) | 105/314 (0.334) | 0.554 / 0.643 (n=65) | 11/96 (0.115) |
| BL-CCPO | dev50 | 0.619 / 0.718 (n=42) | 3/33 (0.091) | 0.625 / 0.708 (n=8) | 0/5 (0.000) |
| BL-CCPO | H300 | 0.438 / 0.585 (n=235) | 15/181 (0.083) | 0.585 / 0.683 (n=65) | 2/60 (0.033) |
| BL-MAGRPO-8 | dev50 | 0.595 / 0.678 (n=42) | 4/41 (0.098) | 0.500 / 0.583 (n=8) | 0/6 (0.000) |
| BL-MAGRPO-8 | H300 | 0.494 / 0.642 (n=235) | 23/232 (0.099) | 0.538 / 0.645 (n=65) | 2/74 (0.027) |
| BL-SHARP | dev50 | 0.643 / 0.742 (n=42) | 2/47 (0.043) | 0.500 / 0.583 (n=8) | 0/6 (0.000) |
| BL-SHARP | H300 | 0.515 / 0.695 (n=235) | 14/267 (0.052) | 0.538 / 0.642 (n=65) | 2/82 (0.024) |
| BL-MaxRL | dev50 | 0.595 / 0.713 (n=42) | 5/40 (0.125) | 0.500 / 0.583 (n=8) | 0/6 (0.000) |
| BL-MaxRL | H300 | 0.489 / 0.641 (n=235) | 19/222 (0.086) | 0.538 / 0.650 (n=65) | 2/73 (0.027) |
| D0′ (a′) | dev50 | 0.524 / 0.630 (n=42) | 6/38 (0.158) | 0.625 / 0.625 (n=8) | 0/6 (0.000) |
| D0′ (a′) | H300 | 0.438 / 0.594 (n=235) | 16/188 (0.085) | 0.508 / 0.600 (n=65) | 1/62 (0.016) |
| direct | dev50 | 0.667 / 0.778 (n=42) | — | 0.500 / 0.655 (n=8) | — |
| direct | H300 | 0.519 / 0.699 (n=235) | — | 0.508 / 0.661 (n=65) | — |
| default-thinking | dev50 | 0.714 / 0.842 (n=42) | — | 0.500 / 0.667 (n=8) | — |
| default-thinking | H300 | 0.557 / 0.727 (n=235) | — | 0.646 / 0.740 (n=65) | — |
| long-thinking | dev50 | 0.690 / 0.855 (n=42) | — | 0.625 / 0.708 (n=8) | — |
| long-thinking | H300 | 0.550 / 0.720 (n=80) | — | 0.750 / 0.775 (n=20) | — |

- Z9 missed. Paired S minus untrained EM was +0.047 [-0.003, +0.097].
- Z10 missed. S scored 0.500 EM. BL-SHARP led the baselines at 0.520.
- Z11 met. Bridge exact woken shares were 0.334 for S and 0.099 for the strongest baseline.
- Z12 met. Untrained swarm EM was 0.453 and default-thinking EM was 0.577.

## Amendment 33 X4 · MuSiQue on Qwen3.8-27B

Training and evaluation used 27.628 GPU-hours. The fit smoke used 0.228 GPU-hours. Its projection was 1294 seconds per full update. Both arms used separate serving and trainer phases, vLLM memory fraction 0.90, gradient checkpointing and 1 action per replay microbatch. MuSiQue uses the frozen initial boards. Evaluation uses fresh engines in the recorded seeded order. Paired 95% intervals use 10,000 question resamples. Long-thinking H300 uses its first 100 questions.

| Order | Checkpoint | Set | EM / F1 | ΔEM vs untrained | ΔEM vs CCPO | Wave-1 EM | P(L) | q_L | Relay fill | Exact woken share | Mean / median s | Tokens/task | Cut / unparsable |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | D0′ (a′) | dev50 | 0.360 / 0.419 | +0.000 [+0.000, +0.000] | +0.020 [-0.100, +0.160] | 0.340 | 0.400 | 0.700 | 0.032 | 0.120 | 4.420 / 4.283 | 210.0 | 0.114 / 0.200 |
| 1 | D0′ (a′) | H300 | 0.297 / 0.367 | +0.000 [+0.000, +0.000] | -0.163 [-0.220, -0.107] | 0.253 | 0.293 | 0.614 | 0.070 | 0.107 | 4.696 / 4.542 | 228.7 | 0.107 / 0.257 |
| 2 | direct | dev50 | 0.440 / 0.484 | +0.080 [-0.100, +0.260] | +0.100 [-0.080, +0.260] | — | — | — | — | — | 12.094 / 10.413 | 320.4 | 0.400 / 0.400 |
| 2 | direct | H300 | 0.450 / 0.510 | +0.153 [+0.090, +0.217] | -0.010 [-0.070, +0.050] | — | — | — | — | — | 11.835 / 10.256 | 312.7 | 0.363 / 0.360 |
| 3 | default-thinking | dev50 | 0.520 / 0.546 | +0.160 [-0.020, +0.320] | +0.180 [+0.020, +0.340] | — | — | — | — | — | 23.387 / 20.769 | 637.3 | 0.380 / 0.380 |
| 3 | default-thinking | H300 | 0.473 / 0.535 | +0.177 [+0.113, +0.243] | +0.013 [-0.047, +0.077] | — | — | — | — | — | 23.586 / 21.829 | 643.0 | 0.357 / 0.353 |
| 4 | long-thinking | dev50 | 0.580 / 0.671 | +0.220 [+0.040, +0.380] | +0.240 [+0.100, +0.380] | — | — | — | — | — | — | 2103.4 | 0.160 / 0.160 |
| 4 | long-thinking | H300 | 0.610 / 0.730 | +0.300 [+0.190, +0.410] | +0.120 [+0.010, +0.230] | — | — | — | — | — | — | 2001.7 | 0.100 / 0.090 |
| 5 | S u8 | dev50 | 0.400 / 0.490 | +0.040 [-0.120, +0.200] | +0.060 [-0.080, +0.220] | 0.440 | 0.600 | 0.667 | 0.167 | 0.533 | 4.011 / 4.056 | 144.0 | 0.000 / 0.000 |
| 5 | S u8 | H300 | 0.483 / 0.576 | +0.187 [+0.123, +0.250] | +0.023 [-0.033, +0.077] | 0.470 | 0.580 | 0.793 | 0.131 | 0.221 | 4.154 / 3.816 | 155.0 | 0.000 / 0.000 |
| 6 | BL-CCPO u5 | dev50 | 0.340 / 0.384 | -0.020 [-0.160, +0.100] | +0.000 [+0.000, +0.000] | 0.340 | 0.360 | 0.778 | 0.059 | 0.069 | 5.354 / 5.110 | 209.5 | 0.089 / 0.120 |
| 6 | BL-CCPO u5 | H300 | 0.460 / 0.551 | +0.163 [+0.107, +0.220] | +0.000 [+0.000, +0.000] | 0.410 | 0.427 | 0.750 | 0.127 | 0.166 | 5.365 / 5.052 | 223.9 | 0.093 / 0.073 |

| H300 checkpoint | TTFT ms | ms/step | S time / row time | Probe-normalized |
|---|---:|---:|---:|---:|
| D0′ (a′) | 1126.8 | 74.9 | 0.885 | 0.851 |
| direct | 741.9 | 38.1 | 0.351 | 0.338 |
| default-thinking | 742.6 | 36.8 | 0.176 | 0.169 |
| S | 1222.6 | 176.8 | 1.000 | 1.000 |
| BL-CCPO | 1224.2 | 87.3 | 0.774 | 0.774 |

- Z13 met. Paired S minus untrained EM was +0.187 [+0.123, +0.250].
- Z14 met. EM was 0.483 for S and 0.460 for CCPO.
- Z15 missed. Exact woken shares were 0.221 for S and 0.166 for CCPO.
