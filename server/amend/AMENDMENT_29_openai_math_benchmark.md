# Amendment 29 — The OpenAI math release as a benchmark (OAI-Math), with predictions

Author ruling, 2026-12-08: use OpenAI's math release as the benchmark. The problems are the papers' own results, solved directly. Make our own split: 100 papers as training data, the rest for validation. Written before any item is built or run.

## 1. Source

- **Repository.** `github.com/openai/math` at commit `231fff3d84657fd4e36282e32c099d048bbe6b68`, Apache-2.0.
- **Fetch.** Use a blob-filtered sparse clone of `CONTENTS.md`, `overview.tex`, `lean/formalization.yaml` and `preprints/*/build/**` (TeX sources). PDFs are not needed. Record the commit, licence, file list and total bytes in `data/raw/oai_math/SOURCES.json`.
- **Units.** The 736 manuscripts linked from `CONTENTS.md` at that commit, in 376 families. Withdrawn manuscripts are not linked there, and superseded versions are not units.
- **Verified flag.** A manuscript is Verified if `lean/formalization.yaml` lists its main result.

## 2. Split

- **By family**, so companion papers never fall on both sides.
- Seed 20261208: shuffle the families, walk them in order, and add a family to the training side whenever the training count stays ≤ 100. Stop at exactly 100 manuscripts. If 100 cannot be reached exactly, take the closest count below it and report it.
- Every other manuscript is validation (636 if the training side has 100).
- Write `data/oai_math/split.json` with family and manuscript ids, the seed and the counts, before any item is written.

## 3. Items

One final-answer question per manuscript, in the style of MathArena's ArXivMath.

### 3.1 Writer

The writer reads the manuscript's main theorem(s) in its TeX source and its abstract. It writes at most one question that meets all of these:

- It is self-contained: it states the problem the main result answers, with every definition needed.
- Its answer is a closed form that MathArena's parser and equivalence check can compare: a number, an expression, an interval, a finite set or a tuple. It is not yes/no, not multiple choice and not a proof.
- The answer does not appear in the question and cannot be read off it.
- The gold answer is the value stated in the paper, with the TeX file and line where it is stated.

If the main result has no such answer, write no item and record the reason.

### 3.2 Check pass

An independent pass, in a fresh context, sees only the question, the gold answer and the TeX. It checks that:

- (a) the gold answer is stated at the cited line;
- (b) the question has a unique answer under its stated definitions;
- (c) the question does not leak the answer.

Drop failing items and record why.

### 3.3 Gold check

As in T2, the pinned MathArena checker accepts the gold answer against itself and rejects three perturbed versions.

### 3.4 Hygiene

As for MathArena data: item text stays out of `code/` and reports, which cite item ids only.

## 4. Runs

Bases: qwen35_9b and qwen38 (Qwen/Qwen3.8-27B). qwen38 runs only after its Amendment 27 fit smoke passes, with its memory settings.

- **Order.** Training items first, then validation items.
- **References.**
  - I0 (direct).
  - I0-think (default thinking).
  - I0-think-long with a 32,768-token cap. The 8,192 cap cut every answer on ArXivMath training.
- **Swarm.** I5 blackboard, untrained, at its T2 settings.
- **Report.** For each base and runtime:
  - accuracy by the MathArena checker, on all items and on Verified items, with 95% item-bootstrap CIs;
  - parsable share and cut share;
  - mean seconds per item and completion tokens.
- **Cap.** 14 GPU-hours.

## 5. Training gate

Train on the training side (Amendment 28's method on I5) only if the best long-thinking reference solves at least 10 training items. A28's teacher needs correct notes. Otherwise report the runs and stop; there is no training on this benchmark.

## 6. Predictions (judgment, written before any item exists)

| Id | Prediction | Basis |
|---|---|---|
| O1 | 0.35–0.65 of manuscripts get an item that passes the check (point 0.50) | Many main results are existence or non-existence statements without a closed-form value |
| O2 | qwen35_9b on validation: every runtime ≤ 0.06 (points: I0 0.01, I0-think-long 0.03, I5 0.02) | It scored 0.000–0.038 on ArXivMath 0826 and 0926 under every runtime; these papers target named open problems |
| O3 | qwen38 I0-think-long on validation ≤ 0.12 (point 0.05) | As O2, with a larger model |
| O4 | The gate fails: the best long-thinking reference solves ≤ 9 training items (point 5) | O2 and O3 on about 50 training items |
| O5 | Accuracy on Verified items is not above the rest by more than 0.03 | Formalization reflects tractability for Lean, not for the solver |

## 7. Order and relation to other amendments

- **CPU now.** Fetch, split, write the items, run the check pass and the gold check. Report item counts by family, field and Verified flag.
- **GPU.** `/workspace/repro_similar` keeps priority until 2026-12-09T16Z. Then run:
  1. A29 on qwen35_9b (training items, then validation);
  2. the A27 qwen38 fit smoke;
  3. A29 on qwen38;
  4. A28 T0–T3.
- **Report.** Create `OAI_MATH_REPORT.md`. Record "Amendment 29 <part> recorded" in STATE.
- **Unchanged.** Hard rules; A49's Stage 2B hold; do not stop a running job; write a question in QUESTIONS.md for any conflict and continue with the other parts.
