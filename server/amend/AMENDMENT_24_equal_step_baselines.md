# Amendment 24 — the published baselines at equal optimizer steps, with law-derived predictions

Applies to qwen35_9b stage D. Releases the A62 holds. Predictions are written before any run.

## 1. Why

- **A19 baselines.** The A19 baselines took one optimizer step per update, while arm S and BL-MAGRPO-8 took eight.
- **A22 and A23.** These left four laws, each with a test:
  - **Sign stability.** A credit rule whose sign on a causally relevant output class is the same in every batch moves that class steadily. A rule whose sign is set by within-batch correlation moves it as a random walk.
    - S holder-exact credit was positive in 8 of 8 updates.
    - BL-MAGRPO-8 holder-exact credit was positive in 5 of 8.
  - **Coupling under Adam.**
    - Holder-only removal credit moved non-holder VALUE − NONE by +1.079 (K1). Non-holder-only credit still moved it by +0.643 (K2).
    - Full credit ≈ K1, not K1 + K2, because Adam responds to the normalized direction, not to the size of the credit.
  - **Aliasing / sync.** Without a sync rule, the lenient final answerer makes woken holders drift to sentences, so relay fill stays low. S's exact-span answerer rule fixed this, but S then answered 0/19 items without the last hop.
  - **Distraction.** At a fixed answerer, removing non-hop cards raised sampled EM by 0.102 pooled and by 0.205 on S u4 boards. The effect shrinks as the answerer is trained: 0.069 on S u8 boards.
- **This amendment.** It runs every swarm baseline at eight optimizer steps per update and tests predictions derived from these laws.

## 2. Arms and protocol

**Arms**, in this order:

| Order | Arm | Credit family |
|---|---|---|
| 1 | BL-CCPO | counterfactual |
| 2 | BL-SHARP | counterfactual plus a broadcast outcome term |
| 3 | BL-MaxRL | broadcast |
| 4 | BL-DrMAS-r2 | broadcast, per-agent normalized |
| 5 | BL-MAPPO | broadcast through a critic |
| 6 | BL-COSAC | regression-based counterfactual |
| 7 | BL-C3-8 | counterfactual continuation |
| 8 | BL-ATGRPO-8 | broadcast to readers (Q37 mapping) |
| 9 | BL-LEAD-8 | judge-gated team advantage |
| 10 | BL-1GRPO | one agent; outside the swarm laws |

**Protocol, shared by every arm:**
- **Card.** Each arm keeps its A19 card's rollout collection, credit, advantage normalizer, KL coefficient and critic.
- **Steps.** Eight optimizer steps per update: 2 passes × 4 task-split minibatches, as in Amendment 22. The policy loss uses the A22 token-ratio clip 0.2 against the adapter before the update. MAPPO's critic takes the same eight minibatch steps.
- **Schedule.** U = 8 updates on the A19 schedule and seeds.
- **Evaluation.** At updates 4 and 8, in the Amendment 22 format: D1 table, P(L1), last hop, q_L, q_¬L, relay fill ρ, woken-holder classes, posted cards and mean task seconds.
- **Cap.** 4 GPU-hours per arm. An arm stopped by the cap reports its last evaluated update.
- **Logging.** For every update, save each reader output's advantage, so that the per-class credit signs can be computed on CPU.

## 3. Predictions

**Base and our method, for reference:**

| Readout | EM | P(L1) | ρ | Woken-holder exact share | q_¬L | Cards per task |
|---|---|---|---|---|---|---|
| Base a′ | 17/50 | 8/50 | 3/42 | 0.11 | 6/39 | 4.84 |
| S u8 | 25/50 | 25/50 | 6/25 | 0.45 | 0/19 | — |

**Universal predictions** (every swarm arm, 1–9, at its last evaluated update):

| Id | Quantity | Prediction | Law |
|---|---|---|---|
| U1 | ρ | ≤ 0.15 | Aliasing: no arm has a sync rule |
| U2 | Woken-holder exact share | ≤ 0.25 | Aliasing |
| U3 | Items answered right without the last hop | ≥ 2 | The sync cost is specific to S |
| U4 | EM | ≤ 24 (S scored 25) | Judgment, not derived: the identity only bounds EM at about 28 |

**By credit family:**

| Id | Arms | Prediction |
|---|---|---|
| F1 | Counterfactual (CCPO, C3-8) | P(L1) ≥ 13/50, EM 17–25 (point 21) |
| F2 | Broadcast (MaxRL, DrMAS-r2, MAPPO, ATGRPO-8) | EM 13–21 (point 17); P(L1) ≤ 16/50 |
| F3 | Family means | Mean P(L1) of {CCPO, SHARP, C3-8} exceeds the mean of {MaxRL, DrMAS-r2, MAPPO, ATGRPO-8} by ≥ 4 items |
| F4 | SHARP, COSAC, LEAD-8 | EM 14–23 (point 19) |
| F5 | Credit signs (computed from the saved advantages) | Holder-exact summed credit is positive in ≥ 7 of 8 updates for CCPO and C3-8; positive in ≤ 6 of 8 for MaxRL, DrMAS-r2 and ATGRPO-8 |

Here "holder exact" means a wave-1 reader whose share holds a gold hop and writes exactly that hop. Gold hops are used only to label outputs.

BL-1GRPO is reported without a law-derived prediction.

## 4. Report

- **BASELINES_REPORT.md.** Add these rows, with optimizer steps per update and in total, and keep the one-step rows labelled.
- **TRAIN_A13_REPORT.md.** Add an "Amendment 24" section with U1–U4 and F1–F5, each marked passed or failed, plus a table of the per-class credit signs.
- **STATE.** Record "Amendment 24 <arm> recorded" after each arm.

## 5. Unchanged

- **Hard rules.** Gold hops never enter training.
- **A49.** The Stage 2B hold stays.
- **Process.** Do not stop a running job. If an arm's card conflicts with the eight-step wrapper, ask in QUESTIONS.md before running that arm; the other arms proceed.
