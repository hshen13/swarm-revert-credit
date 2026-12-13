# Amendment 19 — reproduce the published training methods as baselines

Applies to qwen35_9b stage D. It adds runs and changes none.

## 1. Why

The comparison the paper needs is between our training method and the training methods others have published, run on the same swarm. Arms GT, O, OA, P, B, E and F are our own development arms. GT approximated team-reward GRPO with one line of credit and is not a reproduction of any paper. This amendment reproduces each method from its paper inside the stage-D swarm, under one protocol.

## 2. Methods

Each method was checked against its arXiv record on 2026-12-01.

| Arm | Method (arXiv) | Signal it gives each output |
|---|---|---|
| BL-MAGRPO | MAGRPO, *LLM Collaboration With Multi-Agent Reinforcement Learning* (2508.04652) | The team reward, group-relative, shared by all agents |
| BL-C3 | C3, *The Trace Is the State* (2603.06859) | Alternatives at a decision point, each continued to the terminal reward; advantage against the other alternatives |
| BL-DrMAS | Dr. MAS (2602.08847) | The team reward, normalized per agent with that agent's own statistics |
| BL-ATGRPO | AT-GRPO, *Stronger-MAS* (2510.11062) | Groups by agent and turn, with the reward the paper specifies for its QA/math setting |
| BL-LEAD | LEAD-RL (2611.17041) | The team advantage, gated per subagent report by a training-time rubric judge. The final answer is the only team reward |
| BL-SHARP | SHARP (2602.08335) | Broadcast team reward, plus a Shapley marginal credit per agent, plus the process term, normalized per agent across groups |
| BL-CCPO | CCPO (2603.21563) | The realized outcome minus the outcome with that agent removed |
| BL-COSAC | COSAC (2604.17693) | A ridge-regression additive decomposition, plus counterfactual advantages from fictitious continuations |
| BL-MaxRL | MaxRL (2602.02710) | The likelihood objective with its compute index, using the paper's estimator |
| BL-1GRPO | GRPO (2402.03300) on the one-agent runtime | Group-normalized outcome |
| BL-MAPPO | MAPPO (2103.01955) | GAE with a value head on the shared adapter; the global state is the question plus the board |

**Not reproduced.**
- M-GRPO (2511.13288): it trains a distinct model per agent.
- MAPoRL (2502.18439): it first trains a separate verifier.
- RaR (2507.17746): LEAD-RL already covers a rubric inside the credit.
- Our arms O to F are not baselines.

## 3. Fidelity

**Reproduction cards.** For every method, read the paper and the official code where it is public. Write `baselines/CARD_<arm>.md` with:
1. The update rule as the paper states it, with the equation or section number.
2. The paper's hyperparameters: group size, number of continuations or alternatives, KL and clipping, normalization.
3. The mapping onto the swarm:
   - An agent is a reader slot or the answerer.
   - A turn is a wave.
   - A message or decision point is one reader output at one wave.
   - Removing an agent removes that reader's cards from that wave on, and the run continues.
4. Every deviation the swarm forces, and why.

**Hyperparameters.** Keep the paper's own values where they exist. Where a value conflicts with the common protocol (§4), the protocol wins, and the card says so.

**CPU tests before any GPU.** For each arm, the advantage computation on a hand-built toy batch matches a hand computation written in the card.

**Judges.** Judges (LEAD-RL) use the base model with the adapter off. The judge prompt follows the paper, with the rubric adapted to reader cards. The adaptation is recorded in the card.

## 4. Common protocol

**Shared with arm F.**
- qwen35_9b; the same LoRA configuration, optimizer and learning rate; from the base model (update 0).
- Runtime I8⁗; one shared adapter for all roles.
- The training tasks, seeds and schedule.
- U = 8 updates.

**Rollout budget.** Per update it equals arm F's. Methods that group by task use G = 4 rollouts per task within that budget, or the paper's G if it is smaller.

**Evaluation.**
- Updates 4 and 8, ungated, on the 50 development items, with the same scoring.
- Report EM, F1, mean task seconds, and training GPU-seconds.
- Report paired 95% CIs against arm F update 8 and against D0′ (a′).

**Cap.** 4 GPU-hours per arm. If an arm reaches the cap, report the last completed update.

**Hard rules.** Gold hops and gold hop answers never enter training or judging. The training signal is the task answer, plus what each paper adds (rubric judge, process term) computed without gold hops.

## 5. Order

1. All arms run after arm F finishes. Do not stop a running job.
2. Priority: BL-MAGRPO, BL-C3, BL-DrMAS, BL-ATGRPO, BL-LEAD, BL-SHARP, BL-CCPO, BL-COSAC, BL-MaxRL, BL-1GRPO, BL-MAPPO.
3. Write all cards and CPU tests first. GPU arms start in priority order as their tests pass.
4. A method whose card cannot be completed from the paper and its code is skipped, and the gap is reported.

## 6. Report

Create `BASELINES_REPORT.md` with:
- One row per arm and evaluation: EM, F1, mean task seconds, training GPU-seconds, and the paired CIs.
- The relay breakdown of the D1 table: P(L), q_L, relay fill.
- Links to the cards.
- A deviations table.

Record "Amendment 19 <arm> update 8 recorded" in STATE as each arm finishes.

## 7. Unchanged

- Arm F and amendment 18.
- The development items, one-agent references and scoring.
- Gemma and all other bases. Stage 2B stays held under A49.
