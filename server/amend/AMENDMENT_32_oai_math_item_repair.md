# Amendment 32 · OAI-Math item repair

Author ruling, 2026-12-09: 「修好题目」. It is registered before any A31 H1 or H2 row (SW-16×30min, VOTE-16×30min, LT-30min, LT-32k) is scored. It changes the item set of Amendment 29 and nothing else in A29 or A31.

## 1. What the author found

The author read all 131 items and the cheap rows on 2026-12-09. Item ids only, per A29 §3.4.

- **Rephrasings.**
  - The 23 training items come from 12 families.
  - Family 238 gives six items (01, 06, 07, 09, 10, 11) that ask for the same exponent in different words.
  - Family 154 gives four items (01–04) that are special cases of one statement with an answer of the same form.
  - Each rephrasing counts as a separate item, so one result is scored several times.
- **Constant-name collision.** In 154:01 the gold names a variable `e`. Both I0 and I5 answered the product in juxtaposition and were scored wrong, while the same form was scored right on 154:02–04. The likely cause is that the checker reads `e` as Euler's number.
- **Values known before the paper.** Some items ask for a value that was classical or conjectured before the manuscript. The manuscript's contribution is elsewhere. Examples: 178:01, and 154:03 and 154:04.

## 2. Repair

### 2.1 One item per result

- **Who judges.** Within each family, a fresh-context reviewer sees only the family's accepted questions and golds. No model output is shown.
- **What counts as a duplicate.** Two items are duplicates when they ask for the same quantity, or for the same statement specialized to different parameters with an answer of the same form.
- **Which item is kept.** Keep the lowest item id in each duplicate cluster.
- **Dropped items.** Write them, with their cluster and the kept id, to `data/oai_math/a32_dropped.jsonl`. No A31 arm runs them.
- **Items without a duplicate.** These are kept.

### 2.2 Checker-safe answers

For every kept item:

1. **Rename colliding variables.** Rename any single-letter variable that SymPy or the checker's LaTeX parser reads as a constant or function. This covers at least `e, i, E, I, N, O, Q, S`. Rename it in both question and gold, to an unused letter.
2. **Test equivalent forms.** The pinned checker must accept the gold against three rewrites of itself:
   - `\cdot` removed (juxtaposition);
   - each `\frac{a}{b}` written as `(a)/(b)`;
   - all spaces removed.
3. **Rerun the A29 §3.3 gold check.** The gold must accept itself and reject its three perturbations.
4. **Unrepairable items.** If an item still fails, rewrite the gold in an equivalent accepted form and say so. If that is not possible, drop the item and record the reason.

Confirm the 154:01 failure directly: compare `abcde` against its gold before and after the rename.

### 2.3 Prior-known label

For every kept item, a fresh-context reviewer reads the cited TeX file, the question and the gold. No model output is shown.

- **The question.** Does the manuscript say the answer value for this quantity was already known, conjectured, or a classical bound before this manuscript?
- **The label.** `prior_known` yes or no, with the quoted file and line.
- **Freezing.** The labels are frozen in `data/oai_math/a32_labels.json` before any H1 row is scored.

## 3. What reruns and what changes

- **Frozen files.** Freeze the repaired split as `train.jsonl` and `validation.jsonl` under `data/oai_math/a32/`, each with a `.sha256`. The A29 files stay as they are.
- **Cheap rows (I0, I0-think, I0-think-long, I5).**
  - Rows of kept items whose text did not change keep their outputs.
  - Rows of items whose question or gold changed are rerun.
  - All cheap summaries are recomputed on the kept set. The A29 report also keeps the 131-item numbers, labelled as before repair.
- **A31 calibration.** It may proceed on its first training item if that item is kept unchanged. Otherwise use the first kept training item.
- **H1 and H2.** They run only on the A32 split.
- **Reporting.** Report every arm three ways:
  - all kept items (primary);
  - `prior_known` = no;
  - `prior_known` = yes.

  Each uses the A29 item-bootstrap CIs.
- **Unchanged.** A29 §5 (gate at 10 training items), A31 caps, VOTE on the first 50 validation items, and all predictions D1–D4 and O2–O5 stay as registered. They are scored on the A32 split.

## 4. Predictions (judgment, before the repair runs)

| Id | Prediction | Basis |
|---|---|---|
| R1 | Kept items: training 12–16 (point 14), validation 80–95 (point 88) | 12 training families; validation has 79 families and fewer multi-item families |
| R2 | At least one more kept item besides 154:01 needs a rename or rewrite under §2.2 (point 3 across both sides) | 154:01 shows the failure mode; constant letters are common in analysis items |
| R3 | `prior_known` = yes on 0.25–0.55 of kept items (point 0.40) | Several items in the first read ask for classical or conjectured values |
| R4 | I0 accuracy on `prior_known` = yes exceeds `prior_known` = no by ≥ 0.15 on validation (point 0.25) | Direct answers without thinking can only recall |
