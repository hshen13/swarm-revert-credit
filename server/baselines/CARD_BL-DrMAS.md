# BL-DrMAS

## Published update

Section 4.2, equation (5) and Algorithm 1 normalize the team reward within each agent's active-step subset of the rollout group. Repeated steps of one trajectory count separately. Use the population standard deviation and epsilon 1e-6. The agent-specific advantages enter the clipped objective with optional KL. Appendix C gives G=5 for search and G=8 for math. The search setup uses terminal correctness and an invalid-action penalty with coefficient 0.01. [Paper](https://arxiv.org/html/2602.08847#S4.SS2)

The agent-group option in the official grouped reward code confirms that active-step rewards are retained before grouping and that epsilon is 1e-6. That implementation uses sample SD and passes through a singleton. Use the population moments and centered singleton implied by the published equation. The public search launch template specifies low-variance KL with coefficient 0.01, although the template selects GAE and is not an exact Dr. MAS command. [Official grouped computation at c2f724e](https://github.com/langfengQ/DrMAS/blob/c2f724e7358e7dc5bf2ea792ab07a3b5d90290c9/verl/trainer/ppo/core_algos.py#L497) · [Official search template](https://github.com/langfengQ/DrMAS/blob/c2f724e7358e7dc5bf2ea792ab07a3b5d90290c9/examples/ppo_trainer/run_search.sh)

## Stage D mapping

An agent is a reader slot or the answerer. A wave is a turn and each actual actor output is an active step. The QA mapping subtracts the search coefficient of 0.01 from the shared episode reward for each invalid action. The answerer is penalized for an illegal `MORE` or an unparsable answer. Use the shared task group of four, adapter, optimizer, learning rate and runtime. Preserve per-agent active-step statistics with the shared adapter. Use one accumulated clipped-policy step with completion-token means and the frozen-base low-variance KL loss at 0.01.

## Deviations

The Stage D protocol uses four trajectories where the paper's search setting uses five. The original BL-DrMAS run counted every reader check other than `posted` and `none` as invalid, including content rejections from the card validator. A61 corrects that mapping in BL-DrMAS-r2. A reader is penalized only when `check == "format"`. A well-formed `VALUE` that the validator cannot locate in the evidence receives no invalid-action penalty. The answerer penalty applies in both runs.

## CPU toy batch

For a reader active on rewards [1,1,1,0], its mean is 0.75 and population SD is √3/4. The numerator is +0.25 for each of the first three outputs and −0.75 for the fourth. For answerer rewards [1,0], its independent mean and SD are both 0.5. A reader with one observation gets zero.

For two successful trajectories where the same reader has checks `sentence_not_located` and `posted`, BL-DrMAS-r2 gives both a reward of 1 and a zero advantage. The original mapping gives rewards of 0.99 and 1, producing advantages of about −1 and +1.
