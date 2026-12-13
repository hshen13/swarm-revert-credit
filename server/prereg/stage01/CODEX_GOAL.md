# Swarm-RL: stage 0 (build and complete smoke) and stage 1 (pilot measurements)

## 0. The project

A swarm of N agents built on one language model solves a problem by communicating, and the swarm is trained with
reinforcement learning. Three claims are tested. The numbers are the user's targets; the result is whatever is
measured.

- **C1 speed.** End-to-end token speed at least 10 times that of baseline swarm implementations, and swarm output
  speed about n times that of a single agent.
- **C2 quality.** Held-out accuracy at least 20% (relative) above the best baseline, and a better training curve.
- **C3 rubric.** The rubric that carries the most information about a post's true contribution also gives the
  largest gain when used as the RL reward.

`DESIGN_v0.md` (Chinese) is the design: arms, tasks, metrics, ablations. This file sets the procedure and the
sizes of stages 0 and 1. Where the two differ on procedure or size, this file wins.

Order set by the user: complete smoke first, then run directly. No approval stop between the smoke and stage 1.
The main matrix (stage 2) starts when the main line has locked `prereg/LOCKED_MAIN`, which it does from your
pilot report.

## 1. Read first

`COMMON.md` every round. `DESIGN_v0.md` in the first round and when a task needs it. `lit/` holds the main line's
literature screens (G: single-GPU swarm speed, H: swarm RL, J: credit and rubrics); consult them for a fact, do
not reread them. You do not check citations.

## 2. Bases

| key | repository | role |
|---|---|---|
| qwen35_9b | Qwen/Qwen3.5-9B | full matrix, all ablations |
| gemma4_12b | google/gemma-4-12B-it | full matrix, one seed |
| gemma4_26b | google/gemma-4-26B-A4B-it | reduced set |
| qwen38 | Qwen/Qwen3.8-27B | reduced set; also the frozen judge |
| gemma4_31b | google/gemma-4-31B-it | reduced set |

Pin the revisions already used by `/workspace/arr_fcg/plan/a33` and `a34` or by the shared cache; otherwise
resolve the current revision once on CPU. Write `plan/models.json` before any GPU job. Serving settings that
already work for these models are in `/workspace/arr_fcg` and `/workspace/arr_sd_shared/smoke_cfg` (readable).
LoRA training of Qwen3.5 and Gemma-4 models was done in `/workspace/arr_laserread` (readable: load arguments,
flash-linear-attention for Qwen3.5, eager attention for Gemma-4). Thinking is off in every arm except I0-think.
If a base cannot be trained within 76 GB, it stays in the inference and speed parts and the report says so.

## 3. What to build (`code/swarm/`, one package, CPU tests, README)

**Episode.** Problem x, N agents, R rounds, post cap U tokens. In round r every agent reads the board (all posts
of rounds 1..r-1 in a fixed order) and writes one post; the N posts of a round are generated in parallel from
the same board. After round R an aggregator call reads the full board and gives the final answer. Defaults for
training runs: N=4, R=3, U=128; speed tests also use N up to 64.

**Prompt layout.** Shared part first: system text, task text, board (append-only). Private part last: role
suffix. Baseline structures keep the layout of their own papers (private history first).

**Structures.** I0 single agent; I0-think single agent with thinking on and a completion cap equal to the mean
completion tokens of one swarm episode; I1 single agent sampled N*R+1 times with a vote; I2 debate with full
per-agent history (MAPoRL setting); I3 orchestrator and workers (Kimi PARL, SHARP setting); I4 three-role
pipeline (MAPPA setting); I5 blackboard (ours); I5-nc blackboard where an agent sees only its own posts.

**Tasks.**
- T1 split-evidence multi-hop QA: MuSiQue answerable questions, the paragraphs dealt to the N agents by a seeded
  shuffle so that no agent holds all supporting paragraphs; EM and F1. Two placements of the private evidence,
  both implemented: (a) in each agent's suffix in every round; (b) given in round 1 only. If the seed score of
  qwen35_9b under I0 with all paragraphs is outside 0.20 to 0.80, use HotpotQA distractor instead and record it.
- T2 math: MATH level 5 training split for training; a held-out set of 500 level-5 test problems for testing;
  exact answer match with our scorer.
- T3 HiddenBench (arXiv 2505.11556): test only. If its data is not public or is gated, write `QUESTIONS.md` and
  go on without it.
- Splits by seed 20261126: training pool 2,000, development 200, test 500 per trainable task.

**Engine configurations.** E0 one request at a time, prefix cache off. E1 a round sent at once, prefix cache off.
E2 as E1 with prefix cache on, baseline layout. E3 as E2 with the shared-first layout. E4 as E3 with judge calls
and counterfactual continuations sent in the same batches with shared prefixes, and the post cap. Log cached
prompt tokens per request. E5 of the design is not part of stages 0 and 1.

**Rubrics** (a judge call grades one post; the judge prompt is the rubric, the task, the board before the post,
then the post). U0 post length. U1 one overall score 0 to 10. U2 one yes/no "useful". U3 a fixed checklist of
k=6 yes/no items (new information, verifiable, corrects an error, not redundant, on task, moves toward the
answer). U4 a per-problem checklist derived from the reference solution (which steps or facts the post
establishes). U5 a ranking of the N posts of the round. U6 claims extracted from the post, each judged correct,
new, and later used. Two judges: the base itself, and qwen38 frozen. Rubric wording is written once on
development items and saved in `plan/rubrics/`.

**True contribution of a post** (r, i). Two branches from the board after round r: with the post, and with the
post removed. Each branch continues rounds r+1..R and the aggregator K times with distinct seeds. c = mean
success with the post minus mean success without it.

**Information of a rubric.** Classes of c by sign (negative, zero, positive). Five-fold cross-validation grouped
by problem, multinomial logistic regression from the rubric output to the class. Information = entropy of the
class minus cross-validated cross-entropy, in bits per post, floored at 0, with a bootstrap interval over
problems. Also report bits per 1,000 judge tokens, Spearman and R^2 against c, mutual information with the final
outcome, and judge cost as a share of generation cost.

**Calibration.** g maps the rubric output to expected contribution: ridge regression fitted on the posts that
have a measured c, refitted every 256 episodes from a share rho_cf of new posts (default 5%).

**Training arms.** One LoRA shared by all agents (rank 16, alpha 32, attention and MLP projections), PPO-style
clipped policy gradient with one advantage per post applied to its tokens, G=4 episodes per training problem.
- R1 single agent, reward = final correctness, group = samples of the same problem, with as many samples per
  problem as match the swarm arms' completion tokens.
- R2 swarm, every post of an episode gets the episode's final correctness; group = the G episodes.
- R3 orchestrator only (I3), workers frozen, reward = correctness plus a parallelism term and a worker finish
  term whose weights go linearly to zero over the first half of training.
- R4 swarm (I4), reward = judge's overall score 0 to 10 per action, as MAPPA.
- R5 swarm (I3), reward of a worker = correctness minus correctness with that worker masked, as SHARP.
- R6 swarm (I2), reward = verifier score of the turn plus the mean verifier score of later turns, as MAPoRL.
  Built in stage 0; run in stage 2 only if the budget allows.
- OURS swarm (I5), reward = g(rubric) + lambda * final correctness with lambda=0.5, group = the N posts of the
  same round of the same episode, advantages normalised inside the group.
Learning rate: chosen from {1e-5, 2e-5, 5e-5} by development accuracy of R2 on qwen35_9b x T1 in stage 1, then
fixed for every arm and base. Generation, scoring and training alternate inside one lock hold.

## 4. Stage 0: complete smoke (cap 8 GPU-h inside the lock)

Every cell runs end to end once at toy size. Small bases first; the three large bases one at a time.

| id | covers | size | passes when |
|---|---|---|---|
| S-A | 5 bases x E0..E4 x N in {1, 8} | 8 problems | outputs exist; token speed and cache hits logged; answer agreement between E0 and E4 logged |
| S-B | 5 bases x I0, I0-think, I1..I5, I5-nc x T1..T3 | 8 problems; qwen35_9b and gemma4_12b also 50 development problems for seed scores | parsable answers at least 90%, cut responses below 5% |
| S-C | U0..U6 x two judges, on qwen35_9b and gemma4_12b | 8 episodes | judge output parsable at least 95%; continuations run; c and the information estimator run; note whether a 9B or 12B policy and the 27B judge fit on the card together at the needed concurrency |
| S-D | 5 bases x R1..R6, OURS | 16 episodes, 2 updates | CPU preflight passed; loss finite; adapter saved, reloaded into vLLM, evaluated; peak memory logged |
| S-E | sampling | all | distinct seeds; distinct outputs per problem counted |
| S-F | processes | all | no process of this workspace left after a job; lock released; a forced crash exits; timeouts fire |
| S-G | budget | - | measured generation and training rates per base, GPU-h per training run, proposed stage 2 sizes inside 190 GPU-h and ablations inside 60 GPU-h |

Write `SMOKE_REPORT.md`: one pass/fail row per cell with the log path, then the S-G table. A failed cell is fixed
and rerun; a cell that cannot pass (a base that does not fit, a dataset that is not public) is listed with the
reason and the fallback of this file. Smoke numbers are not results and never enter a results table.
When the report is written, go straight on to stage 1.

## 5. Stage 1: pilot measurements (cap 30 GPU-h; this file and `DESIGN_v0.md` are their registration, copied to `prereg/`)

- **P-1 seed scores.** 5 bases x {T1 (both placements), T2} x {I0, I0-think, I1, I5, I5-nc} on the 200
  development problems. Gives the 0.20 to 0.80 check, the evidence placement (use (b) if it is at most 2 points
  below (a) for qwen35_9b under I5, else (a)), and the completion caps.
- **P-2 speed.** For each base: S(N) = swarm completion tokens per second divided by single-agent completion
  tokens per second, N in {1, 2, 4, 8, 16, 32, 64}, board length about 1K, 4K and 16K tokens, under E4. For
  qwen35_9b, gemma4_12b and qwen38: every structure I2, I3, I4 under E0, E1, E2 and I5 under E0..E4, N=8, R=3, on
  the same 64 T1 problems. Three repeats each. Next to each measured S(N), the bound
  b*B/(W + b*kappa*L) and F/(2P) of `lit/G_swarm_single_gpu_quickscreen.md`, with the constants you measured.
- **P-3 rubric information.** qwen35_9b and gemma4_12b x T1 and T2, untrained policy, I5: 600 posts drawn by seed
  from 150 development episodes, K=4. All of U0..U6 with both judges on the same posts. If the estimated cost
  exceeds 12 GPU-h, reduce the posts to 400, then K to 2, and record it. Selection rule, fixed now: among rubrics
  whose judge cost is at most 30% of generation cost, the one with the most bits per post on qwen35_9b x T1;
  ties go to the cheaper one. Report the table for all four cells.
- **P-4 cost of one run.** R2 with the three learning rates and OURS with the selected rubric, qwen35_9b x T1,
  200 training episodes each, development accuracy before and after. This fixes the learning rate and measures
  GPU-h per run. It is not a result.

Write `PILOT_REPORT.md` (tables, costs, the selected rubric, the proposed stage 2 matrix with GPU-h per cell from
measured rates times 1.2) and `results/report_data.json`. Then make `WAITING_APPROVAL` the last line of
`STATE.md`. Before that stop, queue nothing from stage 2.

## 6. Reporting during the stages

Append to `STATE.md` as COMMON section 4 says. Put a question to the main line only when two readings of this
file lead to different numbers; state the reading you take and continue.
