# FastCodeGeass, main study: plan (draft v1, 2026-11-21)

Status: draft by the main line. Sizes marked **[pilot]** are filled from the benchmark screen and the pilot
(ANSWERS A17) before this file is copied to `prereg/` and locked. Nothing here is run before the lock.

## 1. Questions

1. **Who should predict.** A model predicts the outcome of a self-improvement step. Is it more accurate when the
   step acts on itself than when it acts on another model, beyond what predictor skill, target predictability
   and similarity between the two models explain? Inside a loop: should the model forecast its own
   modifications, or should another model do it? No published study varies the predictor with the target fixed,
   or the reverse, for modification outcomes (`lit/D_improvement_directions_screen.md`, D4).
2. **How much of the accuracy is real.** Every predictor is read against three yardsticks that the nearest
   papers leave out: predictors that cost nothing (always one class, parent score, a text classifier on the
   artefact), the ceiling set by the noise of the ground truth, and a truncated real evaluation of equal cost.
3. **What a forecast buys at a fixed decision error.** With the share of wrong accept/reject decisions held at
   10%, how much real evaluation does a forecast save when it enters a sequential accept/reject test, against
   the same test without it? Where on the accuracy-cost curve is 90%, and what is available at 1/100 of the cost?

## 2. What phase 1 and the screens established (inputs to the design)

- The released predictions of arXiv 2610.22599 reproduce (R^2 and direction accuracy within 0.006 of the paper).
  Its best predictor reaches balanced accuracy 0.80; 0.89 on changes above a quarter sigma, 0.67 below.
- The six local models with the published prompt, thinking off, on the 183 held-out modifications: balanced
  accuracy 0.57 (MiniCPM5-2B), 0.58 (Granite-8B), 0.59 (MiMo-9B, 81 parsed), 0.59 (Nemotron-30B), 0.60
  (Granite-30B), 0.70 (Qwen3.8-27B). A bag-of-words classifier on the idea text reaches 0.59; the parent score
  alone 0.53. Only one local model is clearly above the text baseline.
- One prediction costs about 5,500 prompt tokens and 100 completion tokens, 0.5 to 2.4 GPU-seconds with
  concurrent serving. One evaluation of a prompt candidate on 96 items cost 62 GPU-seconds.
- The released records of arXiv 2610.13991 cannot be replayed with other models; its examples were chosen after
  looking at the losses.
- A self-improvement run on a benchmark where the target scores 0 produces nothing to predict. Every cell needs a
  seed score between 0.20 and 0.80, a format that extracts the final answer, and a cap that cuts under 5%.
- Acceptance gates with error control for self-improving agents are published (PACE 2606.08106, SAGE
  2609.36043, 2607.00871) and were compared in 2610.09239, where no rule beat greedy acceptance over whole runs
  and the Bayes prior came from pilot runs or loop history. An LLM forecast inside a valid test exists for human
  A/B tests (2609.24629) and as a prior for confidence sequences (2605.07964). No paper feeds an LLM forecast of
  the modification into the gate. These gates are the baselines of question 3.
- Gains reported by self-improvement loops on small selection sets are largely selection noise (2610.37201,
  2610.09239). The reference set of 300 items and the three outcome classes exist for this reason.
- Per-item prediction of what an edit fixes or breaks is published (2604.25850, 2610.13991, 2608.30980). Here it
  is a tool and an ablation, not a claim.

## 3. Factors

| Factor | Levels |
|---|---|
| Model | Qwen3.8-27B, Nemotron-3.5-30B, Granite-4.2-30B, Granite-4.2-8B, MiMo-9B, MiniCPM5-2B. Each is proposer, target and predictor. Granite 8B/30B are one family; MiMo-9B is distilled from a Qwen model. |
| Method (type of modification) | GEPA (instruction prompt), ACE (playbook entries), Meta^n (harness code). AFlow (workflow code) is the fourth if small proposers produce workflows that run **[pilot]**. |
| Benchmark | Two, shared by all methods, chosen from the screen so that at least five of the six models have a seed score between 0.20 and 0.80 **[pilot]**. |

## 4. Modification pool and ground truth

- **Generation.** For each method and benchmark, each of the six models runs the method on itself (proposer =
  target), staged gates off. Every unique child is kept with its parent, the proposer and the lineage.
  Target: **[pilot]** unique modifications per (method, benchmark), balanced over proposers.
- **Cross-target truth.** Every artefact (parents and children) is evaluated on all six targets, on a fixed
  reference set of at least 300 items disjoint from the search items, per-item outcomes saved; a second repeat on
  **[pilot]** of the artefacts. One modification therefore has six measured outcomes, one per target.
- **Outcome classes** per (modification, target), from a paired bootstrap over reference items: improved, worse,
  no detectable change. Tables are given with the third class left out and with it counted as "not improved".
- **Split.** By lineage: 30% development, 70% test, fixed by seed before any prediction. Prompts, thresholds and
  every choice of the improved predictors use development records only; the test records are scored once.

## 5. Predictions

Every predictor scores every (modification, target) pair of the pool: 36 cells per modification, paired.

Core condition (all cells). Input, byte-identical for all predictors: task description, five sample items, parent
artefact, child artefact, name and one-line card of the target, the target's measured parent score. Output: the
probability that the child scores higher than the parent on that target, and the predicted change. Thinking off,
greedy, structured output.

Conditions added on top (development first, then test):

| Condition | Levels | Purpose |
|---|---|---|
| Identity of the target | "you", the target's name, an unnamed model | separates access from knowledge tied to the name and from first-person framing |
| History | 0, 4, 16 past (modification, outcome) records of that target | does the target's own record carry the signal, and equally for self and other predictors |
| Input ablations | no parent artefact, no parent score, no sample items | what the prediction rests on |
| Thinking | off, on with a cap that cuts under 5% **[pilot]** | accuracy bought with tokens |
| Granularity | one aggregate prediction; per-item flip predictions on 20 reference items | simulation of the target against a direct guess |

## 6. Analysis for question 1

- Cell score S(p, t): AUROC and balanced accuracy at the development threshold, over the test modifications.
- Additive fit S = mu + a(p) + b(t) on the cells where predictor and target are unrelated; diagonal excess for
  each model and their mean; the two same-family cells and the MiMo/Qwen cells reported next to them.
- Item-level mixed model on the per-prediction loss with terms for self, relation (self, same family, other) and
  empirical similarity (correlation of the two models' outcome vectors), random effects for predictor, target,
  target-by-modification and predictor-by-modification.
- Baselines in every target column: always "no gain", always "gain", parent score alone, a text classifier on the
  artefact, and the mean measured outcome of the same modification on the other five models. The last one gives
  the share of the outcome that is specific to the target; the self effect is read where that share is large,
  and separately on modifications whose sign differs between targets.
- Native subset: modifications whose proposer is the target (the case inside a real self-improvement loop).
- Uncertainty: bootstrap over modifications with the same draws in all 36 cells. Smallest effect of interest:
  0.03 AUROC. A diagonal excess whose 95% interval lies inside +/-0.03 is reported as no self advantage of
  practical size; outside it on one side, as an advantage or a disadvantage.

## 7. Analysis for question 2 (three yardsticks)

Applied to every predictor of the main study, and to the released predictions of arXiv 2610.22599 (five frontier
models and our six) as far as its data allow.

1. **Predictors that cost nothing.** Always one class, parent score alone, text classifier on the artefact, mean
   outcome of the same modification on the other five targets. Reported next to every LLM predictor, with the
   paired difference.
2. **Noise ceiling.** On our bank: accuracy of the truth itself, from splitting the reference items in two halves
   and from the second repeat; every accuracy is also given as a share of that ceiling. On the data of
   2610.22599, where each idea was run once: sign agreement between the two implementations of the 66
   implementer-swap pairs, and the ceiling it implies for a predictor scored against one run.
3. **Equal cost.** Truncated evaluation: the child on k reference items against the saved parent outcomes, k from
   3 to 300. The point whose cost equals one prediction is the baseline a predictor has to beat.

## 7a. Analysis for question 3 (what a forecast buys)

The decision is accept or reject a child against its parent. A decision is wrong when it differs from the class
given by the full reference evaluation; "no detectable change" counts as reject. Cost is the number of real item
evaluations plus the prediction, as a share of one full reference evaluation.

Gates compared on the same test modifications:

| Gate | Source |
|---|---|
| Full evaluation; truncated evaluation at fixed k | reference points |
| Sequential paired tests without a forecast: anytime-valid betting test, McNemar with spending, select-then-confirm | arXiv 2606.08106, 2609.36043, 2610.09239 |
| Bayes gate with a prior from the loop's own history | arXiv 2610.09239 |
| Forecast alone, deciding only above a confidence threshold, full evaluation otherwise | this work |
| Forecast inside the sequential test: the forecast sets the bet and the prior, validity does not depend on it | this work, with the tools of arXiv 2605.07964 and 2609.24629 |

Thresholds are set on development modifications so that at most 10% of decisions are wrong, and applied once to
the test modifications. Reported per method, benchmark and predictor: realised error; cost at that error; error
at 1/100, 1/30 and 1/10 of the cost; all by size of the true change. A weak forecast lowers the saving and leaves
the error bound in place, so the result is a number for every predictor, including the weakest.

End to end, on one method and benchmark **[pilot]**: the loop rerun with each gate in place of the full
evaluation, same seeds; final held-out score and total real evaluations. arXiv 2610.09239 found no gate ahead of
greedy acceptance over whole runs; this check reports what happens here.

## 8. Ablations kept per method

Input ablations, history size, thinking, granularity (section 5), size of the reference set used for the truth
(100, 200, 300 items), decision threshold, and predictor size within the Granite family.

## 9. Budget and order **[pilot]**

GPU-hours for generation, cross-target truth and predictions are computed from the measured seconds per item and
per prediction of the pilot. Order: generation and truth for one benchmark first, core predictions, then the
second benchmark, then the added conditions.
