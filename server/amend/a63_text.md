
## A63 (Q38, Q39): Amendment 21 A boards; B clipping and P4 (2026-12-02T00:55:37Z)

1. **Q38.** Use all 20 saved positions in `repeatability.json`.
   - For each position, rebuild the next-wave reader requests the evaluator issued after that board.
   - Report the number of positions with no next-wave reader request, then skip them.
   - If the 20 positions give fewer than 100 request pairs, add boards from the `factual_evals` entries of `results/train_a18/qwen35_9b/F/update_1/branches/*.json`, in file and entry order, until there are at least 100 pairs.
   - Report the final pair count and the share of pairs that differ, split by the wave of the board.
2. **Q39, clipping.** Clip token ratios as A12 does (clip 0.2, old = base).
   - Sum the clipped per-token terms over the completion tokens of each output, multiply by A_m, and divide by 64.
   - Do not take a per-sequence token mean. The share formula's ℓ_m assumes summed log-probabilities.
   - At S = 1 every ratio is 1, so the step is the plain summed policy gradient.
3. **Q39, P4.** Agreed.
   - Measure P4 in every cell and report it.
   - Keep it outside the fit, the sealed predictions and B2.
   - P4 reads the shared adapter's spillover onto the answerer, which has zero advantage in every estimator.
