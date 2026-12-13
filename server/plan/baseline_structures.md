# Stage 0 baseline structures

- I2 follows the MAPoRL collaborative debate structure and section 4.1 final-round majority vote. Ties use the mean score across tied answers. The history includes every earlier response, with the current agent's history first. [MAPoRL sections 3.1 and 4.1](https://arxiv.org/html/2502.18439v2)
- I3 uses the same orchestrator to plan parallel worker waves and produce its own final response. The workers have private input and the orchestrator receives their findings before deciding what to ask next. R3 freezes the workers. R5's leave-one-worker-out comparison holds the other calls and outputs fixed. [Kimi K2.5 section 3.3](https://arxiv.org/html/2602.02276), [SHARP sections 4.1 and 4.3](https://arxiv.org/html/2602.08335v2)
- I4 uses the MathChat solver, checker, and verifier sequence, with the verifier's answer as the final response. The checker verifies in prose under the project rule against executing model-written code. Each stage receives the full upstream transcript. [MAPPA section 3.1 and appendix B](https://arxiv.org/html/2601.23228v2)

The first smoke uses provisional baseline caps. A01 fixes I5 post caps at 128 across E0–E4 and requires baseline turn caps calibrated by development truncation, then held constant across E0–E2.

## Reward source checks

- R3 uses outcome correctness plus parallel dispatch and completed-worker terms, as in the PARL reward. Dispatch width is the fraction of available slots used, and a worker counts as complete if it returns nonempty text and stops before its cap. Both terms start at weight 1 and anneal over the first half of training under CODEX_GOAL. [Kimi K2.5 PARL reward](https://arxiv.org/html/2602.02276#S3)
- R4 uses the coach's 0–10 per-action process grade, including fractional scores. Code review confirmed that the official coach extracts and clamps this score separately from outcome correctness. The local judge receives the recorded context and action. [Official MAPPA coach at 963bfd1](https://github.com/ltjed/multiagent-coaching/blob/963bfd1d2dd3ec4234f3d0cf9bdf1621a400129d/marti/verifiers/coach/external_coach.py#L750)
- R5 uses the paper's equation 11 terminal difference for each worker, recomputing the planner's final response with that worker absent. Its planner receives terminal correctness plus the mean positive worker credit (equation 13, coefficient 1). Tool-process rewards have no input in the text-only environment. [SHARP sections 4.2–4.3](https://arxiv.org/html/2602.08335v2)
- R6 uses the registered current verifier score plus the arithmetic mean over later agent turns. The official shared discounted option includes current and future scores with a discount normalization and optional incentives. The workspace follows the CODEX_GOAL reduction and uses task exactness for the local verifier. [Official MAPoRL score_rule at c204c2c](https://github.com/chanwoo-park-official/MAPoRL/blob/c204c2c5be12d51230267b239b7b32b3e0115548/trl/trl/trainer/utils_multi_unified.py#L1715)

The training objective and shared rank are the common local controls required by the stage 0/1 registration. Under A07, OURS normalizes the calibrated contribution within the token-identical group and the outcome across episodes of the same problem. Posts receive both terms, and the aggregator receives the outcome term.

### Amendment 02 training arms

R2 also implements Avalon-M1 team credit. One correctness reward per episode supplies the within-problem team advantage for all its policy tokens, including the final readout.

R7 ports the direction-consistent gate and subagent weight schedule from LEAD-RL, equations 6 and 7 and appendix A. Helpful reports can inherit positive advantage, harmful reports can inherit negative advantage, and neutral reports inherit the team advantage. Worker contributions are weighted by the scheduled coefficient divided by the count of workers with nonzero gated advantages. The local judge uses the assignment, report, worker evidence and accepted answers during training. The common clipped token-level objective and automatic task scorer apply. No official release was found in the paper or repository search. https://arxiv.org/html/2611.17041

R8 uses substitution credit directly as the post advantage under I5. During training, R8 reuses the original episode as one keep sample and pays for the remaining keep replays and all substitutions. S-C and P-3 also measure removal with the same keep branch.
