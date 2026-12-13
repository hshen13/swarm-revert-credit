Round 001 built the stage 0 smoke entry points, pinned all five model revisions, and prepared seeded dataset splits. All seven CPU tests passed, including the reward and counterfactual checks. Qwen3.5-9B passed its full-checkpoint CPU preflight, and its inference smoke is running under the shared GPU lock. Gemma-4-12B’s CPU preflight is running in parallel.

MuSiQue development and held-out items come from disjoint subsets of its labeled validation data. HiddenBench reserves eight items for smoke and 57 for held-out evaluation. Exact completion-token matching for I1 and R1 is pending a ruling in [QUESTIONS.md](/workspace/arr_swarm/QUESTIONS.md).

Stage 0 remains open. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.