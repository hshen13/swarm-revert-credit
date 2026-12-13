# Reproduction card: LW2S, "Learning What to Skip" (arXiv 2609.30734v1)

Card written 2026-12-02. Sources read: arXiv HTML `https://arxiv.org/html/2609.30734v1` (full text, all 15 tables, and the 3 figure SVGs, which were enlarged and read visually) and the PDF `https://arxiv.org/pdf/2609.30734v1` (17 pages, ICLR template). The PDF text was extracted from the copy WebFetch cached in this session and compared with the HTML. They match: no extra URLs, seeds or settings appear in the PDF. Nothing was run.

Labels used throughout:
- **PAPER**: stated in the paper (quoted or transcribed exactly).
- **DERIVED**: computed by me from the paper's own numbers. The arithmetic is shown.
- **OURS**: a choice the paper does not make. Each one is the most literal reading I could find and is listed again in §4.3 and §8.

---

## 0. Short answer

- **Code**: no public code found (see §1.2). The paper says it has "released anonymized source code, trace-processing scripts, task identifiers, and generated summary tables as supplementary material". The only likely place is the OpenReview ICLR 2027 submission (forum `npXmXMW9D3`). That page and the OpenReview API sit behind a browser-verification check, which I did not try to get past, so the supplement is **unread**.
- **Compute**: the paper's whole trace set is 43.30 M tokens (19,740 traces). Regenerating it with vLLM batching on one A800 takes about **3 GPU-h (central) to 7 GPU-h (pessimistic)**. Adding baselines, pilots, model loads and a 2× rerun contingency gives a **budget of 25 GPU-h**, against 168 GPU-h in a week. **It fits in one week with a wide margin.**
- **Main risk**: not compute but under-specification. The paper gives no prompts, no decoding settings, no Mistral version, no task-sampling code, no training split for the gate, and no implementation details for the four baselines. Cell-by-cell agreement is realistic only for the derived and checker cells, such as Wilson bounds and counts. Accuracy and saving cells will differ by prompt-dependent amounts unless the OpenReview supplement can be read.

---

## 1. Paper identity and method specification

### 1.1 Identity
| field | value |
|---|---|
| Title | Learning What to Skip: Counterfactual Credit Assignment for Efficient Multi-Agent LLM Workflows |
| Short name | LW2S |
| arXiv | 2609.30734v1, cs.AI, submitted Fri 25 Sep 2026 03:02:57 UTC (360 KB) |
| Licence | CC BY 4.0 (the PDF metadata links `http://creativecommons.org/licenses/by/4.0/`) |
| Authors | Jinfeng Xu (UBC), Zheyu Chen (PolyU), Ziyue Peng (HKUST), Zheng Lin (Univ. of Luxembourg), Shuo Yang (HKU), Jinze Li (HKU), Zheng Xing (Shenzhen Univ.), Mengran Li (Sun Yat-sen Univ.), Victor C. M. Leung (UBC, corresponding) |
| Venue status | OpenReview: "ICLR 2027 Conference Submission14293", forum id `npXmXMW9D3`, created 11 Sept 2026, modified 05 Oct 2026, readers Everyone. The PDF uses the ICLR template. |
| Pages | 17 in the PDF: main text, references, and Appendix A (A.1–A.14) |
| Hardware used by the authors | "one NVIDIA RTX PRO 6000 Blackwell Server Edition", no commercial API (PAPER, A.1) |

### 1.2 Code search (done 2026-12-02)
| where | result | readable? |
|---|---|---|
| arXiv abs page | no Comments field, no code link. "Code, Data, Media" tab shows nothing specific. | n/a |
| Paper text (HTML and PDF) | the only external link is the arXiv abs URL. The Reproducibility Statement claims an anonymized supplement but gives no link. | n/a |
| GitHub repository search: `LW2S` | 3 hits, all unrelated (XCOM "LW2 Secondaries" mods and a profile config) | yes, irrelevant |
| GitHub repository search: `"learning what to skip"` and `2609.30734` | 0 results | — |
| Web search (GitHub, anonymous.4open.science, project page) | no repository, no anonymous.4open.science page, no project page. Only the arXiv PDF and unrelated counterfactual-credit papers (C3 2603.06859, CCPO 2603.21563, COSAC 2604.17693) came back. | — |
| Hugging Face papers page `huggingface.co/papers/2609.30734` | 404 (no HF repo cites the paper) | — |
| alphaXiv `alphaxiv.org/abs/2609.30734` | abstract and authors only. No code link. | — |
| OpenReview search | submission exists (above). The PDF attachment link `/attachment?id=npXmXMW9D3&name=pdf` is listed. Whether there is a `supplementary_material` attachment is unknown. | **No**: the forum page and `api2.openreview.net/notes?id=npXmXMW9D3` both redirect to "Verifying your browser" (a CAPTCHA-style check). I did not try to get around it. |
| arXiv "TeX Source" | exists. Not fetched, because the instruction said no downloads. It could contain commented-out prompts or settings (low probability). | not read |

**Action for the user**: open `https://openreview.net/forum?id=npXmXMW9D3` in your own browser and look for a supplementary-material zip. If it holds the task IDs, prompts and trace JSONL, most of §8 is resolved, and much of the work becomes re-scoring the released traces rather than regenerating them.

### 1.3 Workflows (PAPER unless marked)
**Five-role workflow (main matrix, Qwen2.5-14B scale-up):** $\mathcal{W}=(c_{1},\ldots,c_{K})$ = (planner, executor 1, executor 2, verifier, summarizer), so K = 5. Executing $c_t$ produces $o_t$, and the state is $h_{t}=(x,o_{1},\ldots,o_{t})$. The full workflow yields $y^{\mathrm{full}}$, $R^{\mathrm{full}}\in[0,1]$ and $C^{\mathrm{full}}$.
- Information flow, OURS (literal reading). The planner sees x. Each executor sees (x, plan) independently, which is why executor agreement can be computed "after the executors". The verifier sees (x, plan, o_exec1, o_exec2) and emits a verified answer plus "verifier decision fields". The summarizer sees (x, verifier output) and emits the final answer.
- **Debate-refine (A.7)**: "A framer initializes the problem, two agents produce opposing code proposals, a critic/verifier inspects the candidates, and a finalizer emits the answer." It is used only on MBPP with Qwen2.5-7B. It keeps "the verifier and summarizer intervention interfaces" (critic = verifier, finalizer = summarizer). The proposer and opponent play the executor roles.

**Interventions (traces per task).** DERIVED: Table 2 gives Traces/Tasks = 6.00 in every block (6600/1100, 8940/1490, 1500/250, 1200/200, 1500/250). With 5 components, this equals the full workflow plus 5 single-component omissions: skip_planner, skip_executor1, skip_executor2 ("bypassing an executor", §1), skip_verifier and skip_summarizer. Only skip_verifier and skip_summarizer (and the MBPP two-stage combination of them) are used by any reported policy. The planner and executor skips are needed only to reproduce Table 2's trace and token counts.
- **skip_verifier** (Table 5). Observed prefix: "after both executors". Removed: verifier. Evaluated output: "summarizer or finalizer consumes executor answers; the domain parser scores the final answer".
- **skip_summarizer**. Observed prefix: "after verifier". Removed: summarizer. "verified answer is emitted directly and parsed by the same task parser".
- **two-stage MBPP**. "after executors, then after verifier if blocked". The result is one of the recorded interventions (skip verifier, skip summarizer, or full workflow), scored by unit tests. Cost is the "token cost of selected trace".
- OURS: generate each intervention by **reusing the full run's cached upstream outputs** and regenerating only the components downstream of the omission, with the same per-role seeds. This literally keeps "the rest of the workflow fixed" (§3.2: "only the target component is removed, so reward and cost differences are attributable to that skip action"). Each trace's token cost still counts all of its executed components, prefix included.

**Skip labels from re-runs (Definition 1, Eq. 1, PAPER):**

$$Z_{a}(x,h_{s})=\mathbb{I}[R^{a}\geq R^{\mathrm{full}}]=1. \quad (1)$$

Realized saving: $S_{a}=C^{\mathrm{full}}-C^{a}$. Supervised record (§3.2):

$$(x,h_{s},a,Z_{a},R^{a},R^{\mathrm{full}},C^{a},C^{\mathrm{full}}).$$

**Cost (unnumbered equation, §3.1, PAPER):**

$$C(y)=\sum_{c_{t}\in\mathrm{exec}(y)}\bigl(\mathrm{prompt\_tokens}_{t}+\mathrm{completion\_tokens}_{t}\bigr),$$

"summed over the components executed by trace y". Latency is recorded but "threshold selection uses token cost".

**Rewards**: binary, R ∈ {0,1}. OURS parsers: MATH uses boxed or final-answer extraction plus symbolic equivalence. GSM8K uses the last number after `####` or a "final answer" marker, compared numerically. MMLU uses an option letter A–D. MBPP scores 1 if the program passes the task's asserts, else 0. The paper says only "reward parser" and "unit tests score the result".

**Reported metrics** (PAPER, A intro). Acc = aggregate task reward (%). Deg = "counts individual tasks on which a policy underperforms the full workflow", that is #{i : R_i^sel < R_i^full}. Save is "recorded component-token reduction relative to the full trace for the same task".
- OURS: Save = 100·(Σ_i C_i^full − Σ_i C_i^sel)/Σ_i C_i^full (ratio of sums) as the primary definition. Also compute the mean of per-task ratios, and keep whichever reproduces the fixed-policy rows (Table 12 fixed V/S, Table 8, Table 7) on our traces. Both are free, computed from the same traces.

### 1.4 Gate models (action-specific safety models, §3.3, PAPER)
- One model per (decision stage, skip action), estimating $p_{\theta}(Z_{a}=1\mid x,h_{s},a)$.
- Inputs are "text features from the task and observed component outputs, structured features extracted from intermediate answers, and task metadata". Numerical and option-letter agreement are available after the executors. "verifier answer changes become available only after verification". For code, "executable features indicate whether the observed component outputs pass the visible MBPP unit tests". Features use only the prefix available at that stage.
- Predictor: "TF–IDF text features with standardized structured features in a class-balanced logistic regression model. The text branch uses lowercase unigrams and bigrams with a vocabulary capped at 1,500 features. The structured branch vectorizes prefix metadata and observable agreement or test signals. Training minimizes the regularized, class-weighted logistic loss". If an action's training labels are single-class, "uses a constant predictor for that class". The model is fitted on training traces and scored on calibration traces to pick the threshold.
- scikit-learn mapping:
  - PAPER: `TfidfVectorizer(lowercase=True, ngram_range=(1,2), max_features=1500)`.
  - PAPER: `StandardScaler` on structured features. OURS: `DictVectorizer` before it, `with_mean=False` if kept sparse.
  - PAPER: `LogisticRegression(class_weight="balanced")`. OURS: `penalty="l2", C=1.0, solver="lbfgs", max_iter=1000` (sklearn defaults except max_iter).
  - OURS: `scipy.sparse.hstack` of the two branches.
  - PAPER: `DummyClassifier`-style constant p ∈ {0,1} for single-class labels.
- Structured feature list. Only the items in parentheses are PAPER; the concrete field names are OURS.
  - **Verifier stage**: benchmark, source id, subject/level (task metadata); exec1/exec2 parsed answers present; exec answers equal (numeric for math, letter for MMLU); for MBPP, exec1 passes, exec2 passes, both pass, AST equal; output token counts of planner and executors (OURS).
  - **Summarizer stage**: all of the above, plus verifier answer parsed, verifier changed the answer relative to the executor consensus, verifier verdict field, and (MBPP) verifier passes visible tests.
  - Text: the task text plus the outputs observed at that stage, concatenated with role tags (OURS).

### 1.5 Calibration and abstention (§3.4, A.9, PAPER)
For each action a, sweep τ over the predicted safety probability. Eligible set:

$$\mathcal{T}_{a}=\left\{\tau:\widehat{d}_{a}(\tau)\leq d_{\max},\;\mathrm{UCB}_{1-\alpha}\!\left(\widehat{d}_{a}(\tau),n_{a}(\tau)\right)\leq\rho,\;\widehat{R}_{a}(\tau)\geq\widehat{R}_{\mathrm{full}}\right\}, \quad (2)$$

The terms are defined as follows. $\widehat{d}_{a}(\tau)$ "counts selected calibration examples with $R^{a}<R^{\mathrm{full}}$". $n_{a}(\tau)$ is the selected count. $\mathrm{UCB}_{1-\alpha}$ is a Wilson upper confidence bound on degradation risk, with α the tail probability. "The final threshold is chosen from $\mathcal{T}_{a}$ to maximize cost saving, with optional guard steps that move the threshold above unsafe regions of the calibration sweep. If $\mathcal{T}_{a}$ is empty, the action is excluded."

**Constants (A.9, PAPER):** α = 0.2, d_max = 0, ρ = 0.15, "a threshold grid in increments of 0.05". DERIVED: the grid runs 0.00…1.00 (21 points), because Table 10 shows both τ = 0.00 and τ = 1.00.

**Source-stable selection (PAPER):** "requires the acceptance conditions separately on every source … the eligible set is the intersection of the source-specific threshold sets".

**Wilson bound (DERIVED; the paper does not print a formula):**

$$\mathrm{UCB}(d,n)=\frac{\hat p+\frac{z^2}{2n}+z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}},\qquad \hat p=d/n.$$

The z values are pinned down by reproducing the paper's printed bounds:
- **UCB80** (Table 10, used in Eq. 2): z = Φ⁻¹(1−α) = Φ⁻¹(0.8) = 0.8416, one-sided. Check with d = 0: n = 140 gives 0.503 → "0.5" ✓; n = 50 gives 1.397 → "1.4" ✓; n = 150 gives 0.470 → "0.5" ✓. The two-sided z = 1.2816 would give 1.16, 3.18 and 1.08 ✗.
- **UCB95** (Tables 9 and 11, reporting only): z = 1.96, that is two-sided 95% (one-sided 97.5%). Check: d = 0 with n = 250, 200, 100 gives 1.513, 1.885, 3.699 → "1.5", "1.9", "3.7" ✓. d = 1, n = 100 gives 5.449 → "5.4" ✓. z = 1.645 would give 1.07, 1.34, 2.63 and 4.36 ✗.
- The ρ condition is nearly vacuous. With d = 0, UCB80 ≤ 15% needs n ≥ 5 selected per source (n = 4 gives 15.04%).

**OURS (calibration details the paper leaves open):**
- Sel(τ) = {i ∈ D_cal^s : p_i ≥ τ ∧ G_a(i) = 1}. The guard is applied inside the sweep, as it is at deployment.
- $\widehat R_a(\tau)$ = mean over D_cal^s of (R^a_i if i ∈ Sel(τ), else R^full_i). $\widehat R_{\mathrm{full}}$ = mean R^full_i.
- A source with n_a(τ) = 0 passes trivially (no selection, no risk).
- τ* = argmax over ∩_s T_a^s of the pooled calibration saving. **Ties go to the larger τ.** This is supported by Table 10's MBPP verifier τ = 1.00: under a constant predictor every τ gives the same saving, and τ = 1.00 is chosen only if ties go to the larger τ.
- The "optional guard steps" are not implemented in the primary run and are listed in §8.

### 1.6 Domain-native guards (§3.5, PAPER)
- $G_{a}(x,h_{s})\in\{0,1\}$. "The policy may skip only when $G_{a}=1$." A failed guard excludes the action "even when the learned model assigns it high safety probability".
- **Math verifier-skip**: "executors agree on the same final numeric answer".
- **MMLU**: "choice-letter consensus provides a stress test of agreement-based selection".
- **MBPP**: "permits verifier skipping only when both executor outputs pass the visible unit tests". "Its later summarizer decision uses the observed verifier state and the learned acceptance rule." Verifier test success is evaluated as a standalone guard in A.13.
- Summarizer-skip guard for MATH/MBPP: not stated. OURS: G = 1 iff the verifier output contains a parsable final answer (math) or a parsable code block (MBPP). This follows Table 13's "Redundant late summarization" regime.

### 1.7 Decision rule (§3.6, PAPER)

$$\mathcal{S}_{s}(x,h_{s})=\left\{a\in\mathcal{A}_{s}:p_{\theta}(Z_{a}=1\mid x,h_{s},a)\geq\tau_{a}\;\wedge\;G_{a}(x,h_{s})=1\right\}. \quad (3)$$

If $\mathcal{S}_{s}$ is empty, execute the next component. Otherwise:

$$\pi(x,h_{s})=\argmax_{a\in\mathcal{S}_{s}(x,h_{s})}\widehat{S}_{a}(x,h_{s}). \quad (4)$$

- $\widehat S_a$ is not specified. OURS: the mean saving of action a on the training traces. It only matters where $|\mathcal A_s| > 1$, that is the debate "after executors" stage with {skip_verifier, skip_summarizer}.
- **Fall-through (MBPP two-stage, PAPER):** "the controller first tries to skip the verifier after the executors. If the code-execution guard blocks that action, the workflow runs the verifier, then tries to skip the summarizer." A.4: "applies the learned threshold and code guard jointly at the verifier decision. Rejection by either condition leads to verifier execution and a later summarizer decision. Each task is assigned the reward and token cost of exactly one recorded continuation".
- Proposition 2 guarantees that only recorded single interventions are used. "Savings from separate interventions are never added."
- Single-stage settings (DERIVED from Table 1 and Table 11): "MATH verifier" means 𝒜 = {skip_verifier} at the verifier stage, otherwise full. "MATH summarizer" means 𝒜 = {skip_summarizer} at the summarizer stage. GSM8K and MMLU are verifier-stage only. MBPP slice0 and slice1 in Table 1 are the two-stage policy (Table 9 calls them "two-stage").

### 1.8 Propositions (no experiments needed)
Prop. 1 (non-identifiability of $Z_a$ from full logs) and Prop. 2 (fall-through only selects valid single-stage interventions) are proofs or accounting rules. We reproduce Prop. 2 as an assertion in code (§4.2, check V6).

---

## 2. Every table and figure

Global facts:
- **Seeds**: "fixed random seeds" (Reproducibility Statement) with no values. Named sources: MATH "seed55", MMLU "seed2", MBPP "three initial 50-task seeds", MBPP "slice0/slice1", Mistral MMLU "three rotations".
- **Decoding**: not reported anywhere (Table 5 says only that decoding settings are "fixed within each task family").
- **Backbones**: "Qwen2.5-7B-Instruct", "Mistral-7B-Instruct", "Qwen2.5-14B-Instruct". The paper gives no HF ids or versions.

### Figure 1: "Overview of our LW2S framework." (§3)
- Measures: nothing. It is a schematic, read from `LW2S.svg`.
- **Left, "Observed prefix"**: Task → Planner → Executor 1 and Executor 2 → "Prefix state" (A₁ … A₂). The state feeds "Agreement / Tests / Metadata" ("Including").
- **Middle, "Candidate skip Actions"**: three rows.
  - "Full continuation W_full (baseline)": Verifier → Summarizer → Output.
  - "a_v: skip Verifier": verifier crossed out → Summarizer → Output.
  - "a_s: skip Summarizer": Verifier → summarizer crossed out → Output.
  - Plus a "Fall through path": "a_v blocked" → Verifier → "Gate a_s" → Safe: Skip Summarizer → Output, or Unsafe: Run Summarizer → Output.
- **"Counterfactual Credit" box**: columns "Safety Z" and "Saving S". Rows: baseline / –; Z_v = 1, S_v = C_full − C_v; Z_s = 1, S_s = C_full − C_s.
- **"Action-specific calibrated gate"**: Safety Estimate p_a → Calibration p_a ≥ τ_a; Guard G_a = 1 → "safe set" → Skip (selected action), "Fall through (test a_s later)", or "Abstain (full workflow)".
- Reproduction: a conformance check that our controller implements exactly these paths. No numbers.

### Table 1: main same-protocol matrix (§5.1)
- Caption (PAPER): "Main same-protocol evidence matrix. Acc. and Save are percentages; Acc. superscripts count task-level degradations against the full workflow. No superscript means zero observed degradation. Mistral MMLU averages three rotations."
- Measures: test accuracy, task-level degradations against Full (`^k` below), and token saving, for 6 methods × 6 settings × 2 backbones.
- Benchmark n (DERIVED and PAPER):
  - Qwen, from Table 11: MATH 250, GSM8K 200, MMLU 100, MBPP slice0 100, slice1 100. All Qwen cells are integer multiples of 1/n.
  - Mistral, from Table 9: UCB95 implies MATH 250, GSM8K 200, MBPP 100 and MMLU about 300 (UCB95 rounding to 1.3 with zero degradations needs n ≈ 281–303, consistent with 3 rotations × 100).
  - **But the Mistral accuracy cells are not integer multiples of 1/250, 1/200 or 1/300** (12.6, 12.2, 13.0 on MATH; 38.7, 39.1, 38.3 on GSM8K; 54.6, 55.4, 55.8, 54.2, 57.2 on MMLU). They also cannot be averages of three integer percentages. The Mistral cells are therefore averaged or computed in a way the paper does not describe (§8 Q6).
- All cells transcribed:

| Backbone | Setting | Metric | Full | RouteLLM | GraphPlanner | AutoMix | Prompt-LLM | LW2S |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | MATH verifier | Acc. | 65.2 | 64.8^1 | 65.2^1 | 65.6 | 64.8^1 | 66.4 |
| Qwen2.5-7B | MATH verifier | Save | 0.0 | 14.6 | 11.2 | 18.3 | 20.5 | 25.1 |
| Qwen2.5-7B | MATH summarizer | Acc. | 65.2 | 64.8^1 | 65.2 | 65.2 | 64.8^1 | 65.2 |
| Qwen2.5-7B | MATH summarizer | Save | 0.0 | 11.8 | 9.5 | 14.2 | 16.5 | 18.4 |
| Qwen2.5-7B | GSM8K verifier | Acc. | 88.5 | 88.0^1 | 88.5 | 88.0^1 | 88.0^1 | 88.5 |
| Qwen2.5-7B | GSM8K verifier | Save | 0.0 | 12.7 | 8.9 | 15.8 | 19.1 | 20.6 |
| Qwen2.5-7B | MMLU verifier | Acc. | 73.0 | 73.0^1 | 73.0^1 | 73.0^1 | 72.0^1 | 73.0^1 |
| Qwen2.5-7B | MMLU verifier | Save | 0.0 | 5.8 | 4.3 | 7.0 | 7.7 | 8.6 |
| Qwen2.5-7B | MBPP slice0 | Acc. | 69.0 | 68.0^1 | 69.0 | 69.0 | 67.0^2 | 70.0 |
| Qwen2.5-7B | MBPP slice0 | Save | 0.0 | 16.9 | 13.4 | 22.1 | 24.7 | 28.5 |
| Qwen2.5-7B | MBPP slice1 | Acc. | 63.0 | 62.0^1 | 63.0 | 62.0^1 | 61.0^2 | 63.0 |
| Qwen2.5-7B | MBPP slice1 | Save | 0.0 | 18.5 | 15.2 | 24.9 | 27.0 | 31.2 |
| Mistral-7B | MATH verifier | Acc. | 12.8 | 12.4^1 | 12.8 | 12.6^1 | 12.2^1 | 12.8 |
| Mistral-7B | MATH verifier | Save | 0.0 | 11.3 | 8.8 | 14.6 | 17.0 | 19.1 |
| Mistral-7B | MATH summarizer | Acc. | 12.8 | 12.8 | 13.0 | 13.2 | 12.4^1 | 14.0 |
| Mistral-7B | MATH summarizer | Save | 0.0 | 12.9 | 10.4 | 16.3 | 18.6 | 21.8 |
| Mistral-7B | GSM8K verifier | Acc. | 39.5 | 38.7^1 | 39.1^1 | 39.0^1 | 38.3^1 | 39.5 |
| Mistral-7B | GSM8K verifier | Save | 0.0 | 13.6 | 10.7 | 17.5 | 20.1 | 22.2 |
| Mistral-7B | MMLU verifier | Acc. | 55.0 | 54.6^1 | 55.4 | 55.8 | 54.2^1 | 57.2 |
| Mistral-7B | MMLU verifier | Save | 0.0 | 15.7 | 12.1 | 19.2 | 22.4 | 25.3 |
| Mistral-7B | MBPP slice0 | Acc. | 28.0 | 28.0 | 29.0 | 30.0 | 27.0^1 | 32.0 |
| Mistral-7B | MBPP slice0 | Save | 0.0 | 14.1 | 11.5 | 18.3 | 21.0 | 23.7 |
| Mistral-7B | MBPP slice1 | Acc. | 25.0 | 25.0 | 26.0 | 28.0 | 24.0^1 | 31.0 |
| Mistral-7B | MBPP slice1 | Save | 0.0 | 14.5 | 11.8 | 18.6 | 21.4 | 24.1 |

### Figure 2: "Qwen2.5-7B method summary; lower right is better." (§5.2)
- Measures: a scatter plot. x = "Mean saving (%)" (axis 0–25), y = "Degraded settings" (axis 0–6). Markers: Full (grey square), RouteLLM (triangle), GraphPlanner (diamond), AutoMix (down-triangle), Prompt (cross), LW2S (circle). A shaded band near y = 0 marks the zero-degradation line.
- The plot prints no numbers. DERIVED from Table 1's Qwen rows: x = mean of the 6 Save cells, y = number of settings with a superscript. Visual positions agree: RouteLLM ≈ (13.4, 6), Prompt ≈ (19.2, 6), AutoMix ≈ (17.1, 3), GraphPlanner ≈ (10.4, 2), LW2S ≈ (22.1, 1), Full (0, 0).

| Method (marker label) | Mean saving over 6 Qwen settings (%) = x | Degraded settings (of 6) = y |
|---|---|---|
| Full | 0.00 | 0 |
| RouteLLM | 13.38 | 6 |
| GraphPlanner | 10.42 | 2 |
| AutoMix | 17.05 | 3 |
| Prompt-LLM | 19.25 | 6 |
| LW2S | 22.07 | 1 |

### Figure 3: "Diagnostics. (a) LW2S coverage, saving, and Wilson degradation-risk bounds on Qwen2.5-7B. (b) MBPP component credit under slice shift; LW2S reallocates verifier and summarizer skips while preserving reward." (§5.3)
- **(a) "Selective-safety audit"**. Bars are Save; the y-axis reads "Saving / UCB95 (%)", 0–35. The number above each bar is the selected count, and a red line with dots shows UCB95. Categories: MATH V, MATH S, GSM8K V, MMLU V, MBPP 0, MBPP 1. Values read from the plot match Table 11 exactly: bars 25.1/18.4/20.6/8.6/28.5/31.2, labels 250/250/173/100/100/100, dots 1.5/1.5/1.9/5.4/3.7/3.7.
- **(b) "Component credit under shift"**. y = "Saving (%)", 0–30+. Grouped bars Fixed V / Fixed S / LW2S for MBPP slice0 (24.2 / 16.3 / 28.5) and MBPP slice1 (25.1 / 17.0 / 31.2), with a red "deg=2" marker on slice1 Fixed V. This equals Table 12.

### Table 2: resource accounting (A.1)
- Caption (PAPER): "Resource accounting for reported open-weight traces. Five-role denotes planner, two executors, verifier, and summarizer; Debate denotes debate-refine. Latency is summed component latency and is not used for threshold selection; no commercial API calls are used."
- DERIVED tokens per trace: Qwen7B five-role 1,930; Mistral 2,272; Qwen14B 2,180; Debate 2,617 and 2,553. Summed latency per trace: 4.9 s, 5.8 s, 11.1 s, 8.7 s and 7.1 s. Use these as **calibration targets for prompt and max-token design** (§4.2, check V2).

| Block | Backbone | Workflow | Tasks | Traces | Tokens (M) | Latency (h) | GPU | API |
|---|---|---|---|---|---|---|---|---|
| Main matrix | Qwen2.5-7B | Five-role | 1100 | 6600 | 12.74 | 9.02 | PRO6000 | none |
| Model generalization | Mistral-7B | Five-role | 1490 | 8940 | 20.31 | 14.52 | PRO6000 | none |
| Scale-up diagnostic | Qwen2.5-14B | Five-role | 250 | 1500 | 3.27 | 4.62 | PRO6000 | none |
| Second workflow | Qwen2.5-7B | Debate | 200 | 1200 | 3.14 | 2.90 | PRO6000 | none |
| Second workflow | Qwen2.5-7B | Debate | 250 | 1500 | 3.83 | 2.97 | PRO6000 | none |
| Total | – | – | 3290 | 19740 | 43.30 | 34.04 | PRO6000 | none |

### Table 3: workflow-family coverage (A.2)
- Caption (PAPER): "Workflow-family coverage. The main matrix uses a controlled five-role template; scale-up and debate-refine rows test persistence beyond one backbone and one topology."
- Rows:
  - **Five-role**: MATH, GSM8K, MMLU, MBPP | Qwen2.5-7B, Mistral-7B | main matrix with same-protocol baselines and calibrated skip policies.
  - **Scale-up fixed template**: MATH, MMLU, MBPP | Qwen2.5-14B | larger-backbone diagnostic.
  - **Debate-refine**: MBPP | Qwen2.5-7B | topology diagnostic.
- Reproduction: a conformance table only, at 0 GPU-h.

### Table 4: boundary to adjacent paradigms (A.3)
- Qualitative. Rows: Model routers, Graph/workflow routers, Selective prediction and early exit, Counterfactual MARL credit, Workflow compaction, LW2S. Columns: decision target, supervision, boundary to LW2S. There are no numbers, so nothing needs reproducing.

### Table 5: controlled intervention protocol (A.4)
- Transcribed in §1.3 (skip verifier, skip summarizer, two-stage MBPP; prefix, removed component, evaluated output, accounting).
- Reproduction: a conformance checklist (§7).

### Table 6: baseline inputs, supervision and decision rules (A.5)
| Method | Input state | Training signal | Calibration data | Deployment rule |
|---|---|---|---|---|
| RouteLLM | observed prefix features | binary skip-safe label | same split | threshold sweep; fallback to full workflow |
| GraphPlanner | prefix plus memory features | binary skip-safe label | same split | threshold sweep; fallback to full workflow |
| AutoMix | prefix confidence and action value | trace reward and cost | same split | value threshold; fallback to full workflow |
| Prompt-LLM | task, prefix, candidate action | in-context skip judgment | calibration split | probability threshold; fallback to full workflow |
| LW2S | prefix, agreement, metadata | action-specific intervention label | same split plus source checks | source-stable threshold with guard; fallback to full or later skip |

The text adds: "LW2S organizes prediction and calibration by action and adds source checks, guards, and sequential fall-through" (§5.1). The literal reading is that RouteLLM and GraphPlanner use one pooled model and threshold, with no guard, no source checks and no fall-through.

### Table 7: Qwen2.5-14B scale-up diagnostics (A.6)
- Caption (PAPER): "Qwen2.5-14B scale-up diagnostics. Rows test whether skip-safe and boundary phenomena persist under a larger backbone; Save is token-cost reduction."
- Policies: fixed and consensus only, with no learned gate. DERIVED n from accuracy granularity: MATH seed55 = 50 tasks (steps of 2.0), MMLU seed2 = 100, MBPP slice1 = 100. 50 + 100 + 100 = 250 = Table 2 tasks ✓.

| Setting | Policy | Full | Acc. | Deg. | Save | Interpretation (verbatim) |
|---|---|---|---|---|---|---|
| MATH seed55 | fixed skip verifier | 66.0 | 70.0 | 0 | 25.0 | verifier removal improved reward on this evaluated slice |
| MATH seed55 | executor-consensus verifier skip | 66.0 | 68.0 | 0 | 13.5 | guarded redundancy remained after scaling the backbone |
| MATH seed55 | fixed skip summarizer | 66.0 | 66.0 | 0 | 17.2 | summarizer removal preserved full-workflow reward |
| MMLU seed2 | fixed skip verifier | 82.0 | 83.0 | 3 | 23.6 | boundary case: high saving did not imply safe skipping |
| MMLU seed2 | executor-consensus verifier skip | 82.0 | 84.0 | 2 | 22.0 | consensus did not remove the shared-error failure mode |
| MBPP slice1 | fixed skip verifier | 69.0 | 70.0 | 0 | 24.5 | verifier redundancy persisted on the scaled coding slice |
| MBPP slice1 | fixed skip summarizer | 69.0 | 72.0 | 1 | 17.0 | summarizer removal was not uniformly safe at this scale |

### Table 8: MBPP debate-refine diagnostic, Qwen2.5-7B (A.7)
- Caption (PAPER): "MBPP debate-refine diagnostic on Qwen2.5-7B. Acc. is pass rate, Deg. counts task-level degradations, and Save is token-cost reduction."
- Test: "the 100-task MBPP slice". Which slice is not stated.

| Policy | Full | Acc. | Deg. | Save | Interpretation (verbatim) |
|---|---|---|---|---|---|
| Full workflow | 67.0 | 67.0 | 0 | 0.00 | reference execution of the debate-refine workflow |
| LW2S after executors | 67.0 | 68.0 | 0 | 16.65 | learned verifier/summarizer skip decision after observing proposer and opponent outputs |
| LW2S after verifier | 67.0 | 68.0 | 0 | 16.65 | learned summarizer skip decision after the critic/verifier state is available |
| Hindsight reward-improving skip | 67.0 | 69.0 | 0 | 25.79 | hindsight diagnostic, not a deployed policy |
| Fixed skip verifier | 67.0 | 67.0 | 0 | 27.42 | high-saving fixed intervention that is safe on this evaluated slice |
| Fixed skip summarizer | 67.0 | 68.0 | 0 | 16.65 | fixed late-component omission in the debate-refine workflow |
| Executor-consensus skip verifier | 67.0 | 68.0 | 0 | 16.30 | guard-only early skip based on proposer/opponent agreement |
| Code-guard skip verifier | 67.0 | 68.0 | 0 | 15.42 | guard-only early skip using executable-code evidence |

### Table 9: unified safety-efficiency ledger (A.8)
- Caption (PAPER): "Unified safety-efficiency ledger for headline LW2S evidence. UCB95 is a Wilson upper bound on observed task-level degradation for the evaluated slice; Save is token-cost reduction."
- "LW2S transfer" (Mistral) versus "LW2S final" (Qwen) is undefined (§8 Q7).

| Setting | Backbone | Workflow | Policy | Full | Acc. | Deg. | UCB95 | Save |
|---|---|---|---|---|---|---|---|---|
| MATH verifier | Mistral-7B | Five-role | LW2S transfer | 12.8 | 12.8 | 0 | 1.5 | 19.1 |
| MATH verifier | Qwen2.5-7B | Five-role | LW2S final | 65.2 | 66.4 | 0 | 1.5 | 25.1 |
| MATH verifier | Qwen2.5-7B | Five-role | Full workflow | 65.2 | 65.2 | 0 | 1.5 | 0.0 |
| MATH summarizer | Mistral-7B | Five-role | LW2S transfer | 12.8 | 14.0 | 0 | 1.5 | 21.8 |
| MATH summarizer | Qwen2.5-7B | Five-role | LW2S final | 65.2 | 65.2 | 0 | 1.5 | 18.4 |
| MATH summarizer | Qwen2.5-7B | Five-role | Full workflow | 65.2 | 65.2 | 0 | 1.5 | 0.0 |
| GSM8K verifier | Mistral-7B | Five-role | LW2S transfer | 39.5 | 39.5 | 0 | 1.9 | 22.2 |
| GSM8K verifier | Qwen2.5-7B | Five-role | LW2S final | 88.5 | 88.5 | 0 | 1.9 | 20.6 |
| GSM8K verifier | Qwen2.5-7B | Five-role | Full workflow | 88.5 | 88.5 | 0 | 1.9 | 0.0 |
| MMLU verifier | Mistral-7B | Five-role | LW2S transfer | 55.0 | 57.2 | 0 | 1.3 | 25.3 |
| MMLU verifier | Qwen2.5-7B | Five-role | LW2S final | 73.0 | 73.0 | 1 | 5.4 | 8.6 |
| MMLU verifier | Qwen2.5-7B | Five-role | Full workflow | 73.0 | 73.0 | 0 | 3.7 | 0.0 |
| MBPP slice0 two-stage | Mistral-7B | Five-role | LW2S transfer | 28.0 | 32.0 | 0 | 3.7 | 23.7 |
| MBPP slice0 two-stage | Qwen2.5-7B | Five-role | LW2S final | 69.0 | 70.0 | 0 | 3.7 | 28.5 |
| MBPP slice0 two-stage | Qwen2.5-7B | Five-role | Full workflow | 69.0 | 69.0 | 0 | 3.7 | 0.0 |
| MBPP slice1 two-stage | Mistral-7B | Five-role | LW2S transfer | 25.0 | 31.0 | 0 | 3.7 | 24.1 |
| MBPP slice1 two-stage | Qwen2.5-7B | Five-role | LW2S final | 63.0 | 63.0 | 0 | 3.7 | 31.2 |
| MBPP slice1 two-stage | Qwen2.5-7B | Five-role | Full workflow | 63.0 | 63.0 | 0 | 3.7 | 0.0 |
| MBPP debate-refine | Qwen2.5-7B | Debate | LW2S after exec. | 67.0 | 68.0 | 0 | 3.7 | 16.7 |
| MBPP debate-refine | Qwen2.5-7B | Debate | LW2S after verif. | 67.0 | 68.0 | 0 | 3.7 | 16.7 |
| MBPP debate-refine | Qwen2.5-7B | Debate | Full workflow | 67.0 | 67.0 | 0 | 3.7 | 0.0 |

### Table 10: representative calibration results (A.9)
- Caption (PAPER): "Representative LW2S calibration results. UCB80 is the Wilson upper bound used by the acceptance rule (α=0.2); saving is measured on the calibration traces."
- Columns, verbatim: "calibration size, selected threshold, observed degradation, UCB80, and calibration saving". Backbone: Qwen2.5-7B (implied).

| Setting | cal. n | τ | Deg. | UCB80 | Cal. saving |
|---|---|---|---|---|---|
| MATH summarizer | 140 | 0.95 | 0 | 0.5 | 10.5 |
| GSM8K verifier | 50 | 0.00 | 0 | 1.4 | 26.2 |
| MBPP verifier | 150 | 1.00 | 0 | 0.5 | 24.5 |
| MBPP summarizer | 150 | 0.00 | 0 | 0.5 | 16.6 |

### Table 11: coverage and uncertainty, Qwen2.5-7B (A.10)
- Caption (PAPER): "Coverage and uncertainty for the Qwen2.5-7B LW2S results in Table 1. Selected counts tasks assigned a skip; UCB95 bounds degradation over all evaluated tasks."
- UCB95 uses n = all evaluated tasks, not the selected count (DERIVED check above).

| Setting | n | Selected | Deg. | UCB95 | Save |
|---|---|---|---|---|---|
| MATH verifier | 250 | 250 | 0 | 1.5 | 25.1 |
| MATH summarizer | 250 | 250 | 0 | 1.5 | 18.4 |
| GSM8K verifier | 200 | 173 | 0 | 1.9 | 20.6 |
| MMLU verifier | 100 | 100 | 1 | 5.4 | 8.6 |
| MBPP slice0 | 100 | 100 | 0 | 3.7 | 28.5 |
| MBPP slice1 | 100 | 100 | 0 | 3.7 | 31.2 |

### Table 12: MBPP component-credit diagnostic (A.11)
- Caption (PAPER): "MBPP component-credit diagnostic. n_v and n_s count verifier- and summarizer-skip selections; – denotes unreported counts. Baseline accuracy, degradation, and saving match Table 1." Backbone: Qwen2.5-7B.
- **Consistency flag (DERIVED).** LW2S Save (28.5 and 31.2) exceeds Fixed skip verifier on all tasks (24.2 and 25.1), even though only 69 and 57 tasks skip the verifier and the rest skip the summarizer, whose fixed saving is only 16.3/17.0. Under one-trace-per-task accounting, this requires S_s ≫ S_v on the summarizer-skipped tasks. On our traces, check the oracle bound Σ max(S_v,i, S_s,i) ≥ reported LW2S saving (check V7).

| Slice | Method | Full | Acc. | Deg. | n_v | n_s | Save |
|---|---|---|---|---|---|---|---|
| MBPP slice0 | RouteLLM | 69.0 | 68.0 | 1 | – | – | 16.9 |
| MBPP slice0 | GraphPlanner | 69.0 | 69.0 | 0 | – | – | 13.4 |
| MBPP slice0 | AutoMix | 69.0 | 69.0 | 0 | – | – | 22.1 |
| MBPP slice0 | Fixed skip verifier | 69.0 | 70.0 | 0 | 100 | 0 | 24.2 |
| MBPP slice0 | Fixed skip summarizer | 69.0 | 69.0 | 0 | 0 | 100 | 16.3 |
| MBPP slice0 | LW2S (ours) | 69.0 | 70.0 | 0 | 69 | 31 | 28.5 |
| MBPP slice1 | RouteLLM | 63.0 | 62.0 | 1 | – | – | 18.5 |
| MBPP slice1 | GraphPlanner | 63.0 | 63.0 | 0 | – | – | 15.2 |
| MBPP slice1 | AutoMix | 63.0 | 62.0 | 1 | – | – | 24.9 |
| MBPP slice1 | Fixed skip verifier | 63.0 | 61.0 | 2 | 100 | 0 | 25.1 |
| MBPP slice1 | Fixed skip summarizer | 63.0 | 63.0 | 0 | 0 | 100 | 17.0 |
| MBPP slice1 | LW2S (ours) | 63.0 | 63.0 | 0 | 57 | 43 | 31.2 |

### Table 13: failure and abstention taxonomy (A.12)
Qualitative. Three regimes, each with observable state, mechanism, evidence and LW2S response:
- **Shared wrong consensus** (evidence: MMLU verifier boundary, Table 15, Qwen2.5-14B MMLU rows).
- **Superficial code agreement** (MBPP slice1 AST-guard degradation, Table 14).
- **Redundant late summarization** (MATH summarizer, MBPP two-stage and debate-refine rows).

Reproduction: show that each regime occurs in our traces, with counts (§7).

### Table 14: MBPP guard and structural diagnostics (A.13)
- Caption (PAPER): "MBPP guard and structural diagnostics on unseen 100-task slices. Verifier/summarizer AST equality is a hindsight diagnostic; all other conditions use outputs available at their decision stage." Backbone: Qwen2.5-7B.
- These are guard-only policies:
  - "both executors pass", "Executor AST equality" and "both pass + AST" are single-stage verifier skips (§5.4 gives savings for two of them: 15.75% guarded on slice0 and 12.89% on slice1).
  - "verifier passes tests" is a summarizer skip after verification.
  - "verifier/summarizer AST (hindsight)" is a hindsight summarizer skip.
- DERIVED: "verifier passes tests" selects 69 and 63, exactly the Full pass counts. This suggests the visible tests and the scoring tests are the same (§8 Q11).

| Slice | Condition | Full | Acc. | Deg. | Selected |
|---|---|---|---|---|---|
| slice0 | both executors pass | 69.0 | 70.0 | 0 | 69 |
| slice0 | Executor AST equality | 69.0 | 70.0 | 0 | 93 |
| slice0 | both pass + AST | 69.0 | 70.0 | 0 | 65 |
| slice0 | verifier passes tests | 69.0 | 69.0 | 0 | 69 |
| slice0 | verifier/summarizer AST (hindsight) | 69.0 | 69.0 | 0 | 99 |
| slice1 | both executors pass | 63.0 | 63.0 | 0 | 58 |
| slice1 | Executor AST equality | 63.0 | 61.0 | 2 | 94 |
| slice1 | both pass + AST | 63.0 | 63.0 | 0 | 58 |
| slice1 | verifier passes tests | 63.0 | 63.0 | 0 | 63 |
| slice1 | verifier/summarizer AST (hindsight) | 63.0 | 63.0 | 0 | 100 |

### Table 15: MMLU verifier-skip degradation case (A.14)
- Caption (PAPER): "MMLU verifier-skip degradation case. Skipping retains the executors' shared wrong option A, while verification corrects it to the gold option C."
- **Task identity verified (DERIVED).** `mmlu_test_13860` is row 13860 (0-indexed) of `cais/mmlu`, config `all`, split `test` (14,042 rows). Its subject is virology, the question is "What is a virus pandemic?", and answer = 2 (C). Checked via the HF datasets-server rows API. This fixes the MMLU ID convention as `mmlu_test_{row}`.

| Example | Subject | Short prompt cue | Failure signal | Skip | Verifier | Gold |
|---|---|---|---|---|---|---|
| mmlu_test_13860 | virology | What is a virus pandemic? | executor consensus A/A | A | C | C |

### In-text numbers not in any table (also aligned in §7)
- §5.3: "LW2S selects verifier skipping on 57 tasks" (slice1).
- §5.4: on the "three initial 50-task seeds" (MBPP), summarizer skipping keeps the full pass rate with 0 degradations, and verifier skipping "improves pass rate by three tasks in aggregate".
- §5.4: slice0 guarded verifier removal goes 69% → 70%, 0 degradations, **15.75%** saving.
- §5.4: slice1 unguarded verifier skip goes 63% → 61% with 2 degradations; the code guard restores the pass rate with **12.89%** saving as a single-stage policy; two-stage LW2S saves 31.2%.
- §5.5: AST equality alone selects 94 of 100 slice1 tasks, with 2 degradations.
- §5.6 and A.7: debate full 67.0%, LW2S 68.0% / 16.65%, fixed summarizer equal, fixed verifier 67.0% / 27.42%.
- A.6: 14B MMLU 82.0 → 83.0 (fixed) and 84.0 (consensus).
- §4.2 and A.10: MMLU coverage 100/100.

---

## 3. Settings

### 3.1 Benchmarks
| benchmark | paper usage (PAPER and DERIVED) | source the paper does not name; OURS literal choice | full size |
|---|---|---|---|
| MATH | Qwen7B test 250 (shared by the "MATH verifier" and "MATH summarizer" settings; both have Full 65.2 and n = 250). Calibration 140 for the summarizer action. Qwen14B "seed55" = 50 tasks. Mistral 250 per UCB95. | `EleutherAI/hendrycks_math` (7 configs; test 5,000; MIT). `hendrycks/competition_math` is **disabled** on HF (DMCA). Alternative: `HuggingFaceH4/MATH-500`. Sample with `random.Random(seed).sample` over test (OURS). | test 5,000 |
| GSM8K | Qwen7B test 200, calibration 50 (one 50-task seed). Mistral 200 per UCB95. | `openai/gsm8k`, config `main`, split test (MIT) | test 1,319 |
| MMLU | Qwen7B test 100. Qwen14B "seed2" = 100. Mistral "three rotations" (n ≈ 300 per UCB95). ID format `mmlu_test_{row}` confirmed. | `cais/mmlu` config `all` split test (MIT) | test 14,042 |
| MBPP | test slices "slice0" and "slice1", 100 each ("two disjoint unseen 100-task slices"). Calibration "three initial 50-task seeds" = 150 (Table 10 n = 150). Debate: one 100-task slice. 14B: slice1. | `google-research-datasets/mbpp` config `full` (CC-BY-4.0). OURS: slice0 = test[0:100], slice1 = test[100:200] by task_id order; calibration seeds = 3×50 sampled from test[200:500] with seeds 0, 1, 2. **All of this is a guess (§8 Q4).** | full: train 374 / val 90 / test 500 / prompt 10 |

**Task-count ledger (DERIVED):**
- Qwen7B: 1,100 tasks. Known parts: MATH 250 + 140, GSM8K 200 + 50, MMLU 100, MBPP 200 + 150 = 1,090. **10 tasks unaccounted** (MMLU calibration?), and **no separate training set is visible** (§8 Q1).
- Mistral: 1,490 tasks. Known: about 950 test (250 + 200 + 300 + 200) plus probably 340 calibration. About 200 unaccounted.
- 14B: 250, fully accounted (Table 7).
- Debate: 200 + 250. Composition unknown: one 100-task test slice plus calibration or training.

### 3.2 Models
| paper name | HF id (OURS; the paper gives none) | notes |
|---|---|---|
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | main matrix, debate |
| Mistral-7B-Instruct | **version unspecified**. Default `mistralai/Mistral-7B-Instruct-v0.3`; pilot v0.1/v0.2/v0.3 on 100 non-test GSM8K tasks and pick the one whose five-role Full accuracy is closest to 39.5% (MATH 12.8%). | §8 Q5 |
| Qwen2.5-14B-Instruct | `Qwen/Qwen2.5-14B-Instruct` | scale-up |
| Gate | sklearn logistic regression (no neural network) | CPU |

### 3.3 Prompts and decoding
- **Prompts**: none are given. Table 5 says only that prompts are fixed within each task family. OURS templates (minimal; all use the model's chat template):
  - **Planner**: "Read the task and write a short numbered plan (no final answer)."
  - **Executor k**: "Task + Plan. Solve the task." Format: MATH `\boxed{}`, GSM8K `Final answer: <number>`, MMLU `Answer: <A–D>`, MBPP one ```python block defining the function used in the shown tests.
  - **Verifier**: "Task + Plan + Candidate 1 + Candidate 2. Check them; output `VERDICT: CORRECT|REVISED` and the final answer in the task format."
  - **Summarizer**: "Task + verified output (or both candidates if no verifier ran). Output only the final answer in the task format."
  - **MBPP**: the prompt shows the task text and the `test_list` asserts (the "visible" tests).
- **Decoding**: not reported. OURS:
  - Executors sample with temperature 0.7, top_p 0.95 and a fixed per-(task, role) seed, so the two executors can disagree. Table 14 shows they disagree on some tasks (AST equal on 93–94 of 100).
  - Planner, verifier and summarizer decode greedily (temperature 0).
  - max_new_tokens 512 for every role (1,024 for MATH executors).
  - Then shorten until full-trace tokens per task are about 2.3k on average for Qwen7B: the 1,930 tokens/trace average over 6 trace types implies about 2.3k for the full trace if skips save about 20% (DERIVED estimate).
  - Truncation rate must stay under 2%.

### 3.4 Hyperparameters (PAPER)
- α = 0.2, d_max = 0, ρ = 0.15, τ grid step 0.05.
- TF-IDF: lowercase, unigrams and bigrams, max 1,500 features.
- Class-balanced, regularized logistic regression; constant predictor for single-class labels.
- UCB80 for acceptance, UCB95 for reporting.

### 3.5 Compute reported (PAPER, Table 2)
19,740 traces, 3,290 tasks, **43.30 M tokens**, **34.04 h summed component latency**, one RTX PRO 6000 Blackwell, no API. "We do not reconstruct end-to-end wall-clock time".

---

## 4. Implementation plan

### 4.1 Modules and data flow
```
data/            load_tasks.py     → tasks_{bench}_{source}.jsonl (task_id, prompt, gold, tests, meta)
                 ID rules: math_test_{idx}, gsm8k_test_{idx}, mmlu_test_{row}, mbpp_{task_id}
workflow/        roles.py          prompt builders for planner/executor/verifier/summarizer and the debate roles
                 engine.py         stage-wise batched vLLM runner. Runs stage t for all tasks, then t+1.
                                   Caches outputs per (task, role, input-hash, seed).
                 interventions.py  builds 6 traces per task by reusing cached upstream outputs
                 accounting.py     prompt/completion tokens from vLLM RequestOutput, plus per-request latency
reward/          math_eq.py, gsm8k.py, mmlu.py, mbpp_exec.py
                 mbpp_exec.py: sandboxed subprocess, per-test timeout, AST normalisation
traces/          {model}_{workflow}.jsonl  (schema = A.1 list: task id, split, prompt, gold, component outputs,
                 per-intervention outputs, rewards, component tokens, latency, agreement, verifier
                 fields, code outcomes, guards)
gate/            features.py       stage-restricted text and structured features (asserts no future leakage)
                 lr.py             TF-IDF(1–2gram, 1,500) + scaled structured + balanced LR; constant fallback
                 calibrate.py      Eq. 2 sweep, Wilson z = 0.8416, per-source intersection, tie → max τ
                 policy.py         Eq. 3/4, fall-through, single-trace assignment
baselines/       routellm.py (encoder classifier), graphplanner.py (kNN memory features + classifier),
                 automix.py (self-verification confidence + value threshold),
                 prompt_llm.py (P(Yes) via logprobs), fixed.py, random.py, consensus.py, guard_only.py
eval/            metrics.py        Acc, Deg, Save (both aggregations), Wilson UCB95 (z = 1.96), coverage
                 tables.py         emits every table and figure in the paper's layout and fills §7 "ours"
```
Flow: tasks → full run → interventions → rewards → traces JSONL → (train / cal / test split by source) → per-action LR → calibration → policy on test → metrics → tables.

### 4.2 Validation checks (must pass before alignment)
- **V1 Ledger.** Traces/tasks = 6 for every block. Report tokens and traces in the Table 2 layout.
- **V2 Token-scale target.** Mean tokens per trace within ±30% of the DERIVED targets (1,930 / 2,272 / 2,180 / about 2,600). If outside, adjust max_new_tokens and prompt length on **non-test** tasks only.
- **V3 Wilson unit test.** Reproduce Table 10 UCB80 (0.5/1.4/0.5/0.5) and Tables 9/11 UCB95 (1.5/1.9/3.7/5.4/1.3 with n = 300) exactly to 1 decimal.
- **V4 Parsers.** Gold answers score 1 against themselves. Every MBPP reference `code` passes its own `test_list` (100%). The MMLU letter parser passes on 50 hand-checked outputs.
- **V5 Leakage.** Verifier-stage feature vectors contain no verifier or summarizer tokens. Tested by assertion on role tags. Debate likewise.
- **V6 Prop. 2 accounting.** Every test task is assigned exactly one recorded trace ∈ {skip_v, skip_s, full}. n_v + n_s + n_full = n. Savings are never summed across interventions.
- **V7 Oracle bound.** Per-task max over {0, S_v, S_s} saving ≥ the LW2S saving on the same traces. Report the oracle next to Table 12.
- **V8 Prefix identity.** For each task, the planner and executor outputs hash-match between the full, skip_verifier and skip_summarizer traces.
- **V9 Derived figure check.** The Fig. 2 points recomputed from our Table 1 equal what our plotting code draws.
- **V10 Integer granularity.** Each Acc equals k/n for our n. Flag any Mistral rotation averaging explicitly.
- **V11 Fixed-policy sanity.** Fixed skip verifier and fixed skip summarizer rows are computed directly from intervention rewards, with no model. These are our most trustworthy alignment rows.

### 4.3 Unspecified details and the most literal choice (OURS)
| # | detail | most literal choice | how to de-risk |
|---|---|---|---|
| U1 | role prompts | minimal templates in §3.3 | pilot on non-test tasks. Target Full accuracy and tokens/trace. |
| U2 | decoding (temperature, top-p, max tokens, seeds) | executors T = 0.7 / top_p 0.95 / seeded; other roles greedy; 512 max | V2 and V8 |
| U3 | intervention generation | reuse the cached prefix; regenerate only downstream components with the same seeds | V8 |
| U4 | Mistral version | v0.3 default; pilot v0.1/v0.2/v0.3 | Full accuracy 39.5 (GSM8K) |
| U5 | MATH source and sampling | hendrycks_math test, Random(seed).sample | none possible without task IDs |
| U6 | MBPP slices and calibration seeds | test[0:100], test[100:200]; calibration 3×50 from test[200:500] | supplement task IDs |
| U7 | training traces for the LR | cross-fit across calibration sources: fit on the other sources and score source s; for test, fit on all calibration sources. Variant B: 2 extra 50-task training seeds per benchmark, labelled as a deviation (+≈0.2 GPU-h). | report both |
| U8 | LR regularisation and solver | sklearn default C = 1.0, L2, lbfgs, max_iter 1,000 | — |
| U9 | structured feature list | §1.4 list | ablate by dropping groups |
| U10 | guard inside the calibration sweep; tie rule; n = 0 sources | guard inside; tie → larger τ; n = 0 passes | report τ* against Table 10 |
| U11 | "optional guard steps that move the threshold above unsafe regions" | not applied in the primary run. Variant: after τ*, raise τ past any grid point whose selected set contains a degradation in any source. | |
| U12 | Ŝ_a | mean training saving per action | matters only for debate "after executors" |
| U13 | summarizer-skip guard (MATH, MBPP stage 2) | verifier output has a parsable answer or code | |
| U14 | Save aggregation | ratio of sums (also report mean of ratios) | fixed rows decide |
| U15 | RouteLLM adaptation | one pooled encoder classifier (OURS base: `google-bert/bert-base-uncased`, fine-tuned 3 epochs) on prefix text + action token → P(safe). Threshold sweep. | the paper names no router variant (§8 Q8) |
| U16 | GraphPlanner adaptation | pooled LR on prefix TF-IDF + "memory features" = top-k (k = 8, OURS) cosine-nearest training prefixes' safe-rate and mean saving | |
| U17 | AutoMix adaptation | confidence = fraction of k = 4 (OURS) few-shot self-verification samples judged "correct" by the same backbone; value = conf·Ŝ_a; skip if value ≥ threshold | |
| U18 | Prompt-LLM | the same backbone answers "Can <component> be skipped without changing the final answer's correctness? Yes/No". p = softmax over the {Yes, No} logprobs. Threshold sweep on the calibration split. | |
| U19 | baseline threshold objective | max calibration saving s.t. $\widehat R(\tau)\ge\widehat R_{\mathrm{full}}$ (pooled; no d_max, Wilson or source checks) | sensitivity: add d̂ = 0 pooled |
| U20 | Hindsight reward-improving skip (Table 8) | H1: per task pick a skip with R^a > R^full (prefer larger saving); else the skip with R^a = R^full and the largest saving; else full. H2: maximum reward, ties broken by the smallest saving. Report both against 69.0 / 25.79. | |
| U21 | "Executor-consensus" for code (Tables 7, 8) | AST equality after normalisation (OURS). For math: numeric equality. For MMLU: letter equality. | |
| U22 | Mistral "rotations" and "LW2S transfer" | rotations = 3 calibration/test rotations over MMLU sources, 100 test tasks each; average Acc and Save over rotations, sum Deg. Transfer = the same pipeline retrained on Mistral traces (variant: apply Qwen-trained gate and τ). | §8 Q6–Q7 |
| U23 | latency | per-request latency (arrival → finish) from vLLM metrics. Not comparable to the paper's (batching, different GPU). | |
| U24 | MBPP scoring tests | the same `test_list` as visible (DERIVED hint from Table 14). Variant: add `challenge_test_list`. | |

---

## 5. One-week single-A800 plan

### 5.1 Throughput assumptions (OURS, vLLM, bf16, A800 80 GB)
- **Central**: 40% of the paper's recorded tokens are completions. Decode 2,000 tok/s for 7B and 1,000 tok/s for 14B; prefill 20k and 10k tok/s. Stage-wise batching over all tasks.
- **Pessimistic**: 50% completions; decode 1,000 and 500 tok/s; prefill 10k and 5k tok/s; no prefix reuse (all 25 component calls per task regenerated instead of 14).

### 5.2 Per table and figure (cheapest first)
| order | item(s) | new GPU work | GPU-h central / pessimistic | exact setting or labelled cut |
|---|---|---|---|---|
| 0 | Fig. 1, Tables 3, 4, 5, 6, 13 | none (conformance and spec) | 0 / 0 | exact (qualitative). Table 13 is filled with regime counts from our traces. |
| 1 | Setup smoke test, Wilson unit test (V3), parser tests (V4) | 20 tasks × 4 benchmarks, Qwen7B | 0.1 / 0.2 | — |
| 2 | Prompt and decoding pilot (U1, U2) on **non-test** tasks | ≈ 3 configs × 4 benchmarks × 50 tasks, full trace only | 0.5 / 1.0 | labelled "pilot" |
| 3 | **Table 7** (Qwen14B: MATH seed55 50, MMLU seed2 100, MBPP slice1 100) | 250 tasks × 6 traces (1,500) | 0.42 / 1.00 | exact policies (fixed/consensus). Task samples are a CUT unless IDs are available. |
| 4 | **Qwen7B five-role traces**, which feed Tables 10, 11, 12 (fixed and LW2S rows), 14, 15, Fig. 3, Table 1 Qwen Full/LW2S, Table 9 Qwen rows | 1,100 tasks × 6 (6,600) | 0.81 / 1.95 | exact sizes. Training split per U7. Table 15: also run `mmlu_test_13860` as a one-task case if it is not in our MMLU sample (≈0 GPU-h). |
| 5 | Tables 10/11/12/14/15, Fig. 3 | CPU only (LR, calibration, guards, AST, sandbox) | 0 / 0 | exact procedure |
| 6 | **Table 8** and Table 9 debate rows | debate workflow, 200 + 250 tasks × 6 (2,700) | 0.45 / 1.07 | composition of the 450 tasks is a CUT (U6). Test = one 100-task MBPP slice. |
| 7 | Qwen baselines, which feed Table 1 Qwen half, Fig. 2, Table 12 baseline rows | Prompt-LLM (≈2.2k judgements), AutoMix (k = 4 self-verifications), RouteLLM encoder fine-tune; GraphPlanner on CPU | 0.4 / 0.8 | APPROX baselines (U15–U19) |
| 8 | Mistral version pilot (U4) | 3 versions × 100 GSM8K non-test tasks, full trace | 0.2 / 0.4 | labelled "pilot" |
| 9 | **Mistral five-role traces**, which feed Table 1 Mistral half and Table 9 Mistral rows | 1,490 tasks × 6 (8,940) | 1.30 / 3.10 | rotation protocol per U22 is a CUT |
| 10 | Mistral baselines | as in 7 | 0.4 / 0.8 | APPROX |
| 11 | **Table 2** ledger | none | 0 | tokens and traces aligned. Latency is reported but not aligned (hardware). |
| — | vLLM start-up and model loads (about 10 × 5–10 min) | — | 1.0 / 1.5 | — |
| | **Subtotal** | | **5.6 / 11.8** | |
| | **Budget with 2× rerun contingency on the pessimistic figure** | | **≈ 25 GPU-h** | |

Generation alone, at the paper's exact scale of 43.30 M tokens: **2.98 GPU-h central, 7.1 GPU-h pessimistic** (Qwen7B 0.81/1.95, Mistral 1.30/3.10, Qwen14B 0.42/1.00, Debate 0.45/1.07). Disk: ≈ 59.3 GB of weights, and traces under 1 GB. CPU: MBPP sandbox runs about 19.7k traces × ≤ 3 programs × 3 asserts (minutes on 16 cores); LR and calibration take seconds.

### 5.3 Calendar (7 days, one A800)
- **Day 1.** Download weights and data (§6). Build data/, workflow/, reward/ and the sandbox. Pass V3 and V4. Smoke run (order 1). Prompt pilot (order 2). Fill the conformance tables (order 0).
- **Day 2.** Table 7 run (order 3) and its alignment. Start the Qwen7B 1,100-task traces (order 4), which finish the same day.
- **Day 3.** CPU: gate, calibration, policy. Produce Tables 10, 11, 12 (fixed/LW2S), 14, 15 and Fig. 3, plus the Table 1 Qwen Full/LW2S columns. GPU: debate traces (order 6), then Table 8.
- **Day 4.** Qwen baselines (order 7), then Table 1 Qwen half, Fig. 2 and Table 12 baseline rows. Mistral pilot (order 8). Mistral traces overnight (order 9).
- **Day 5.** Mistral LW2S and baselines (order 10), then Table 1 Mistral half, Table 9 and Table 2.
- **Day 6.** Fill all §7 templates. Diagnose cells outside tolerance. Rerun from the contingency budget only for confirmed bugs (no tuning on test).
- **Day 7.** Buffer and freeze. Write the alignment report.

**Verdict: fits in one week.** The planned GPU use (≈ 6–12 GPU-h, ≤ 25 with contingency) is under 15% of a week's GPU time. The calendar is driven by engineering (workflow engine, sandbox, four baseline adaptations), not by the GPU.

---

## 6. Download list (checked via the HF API on 2026-12-02; nothing downloaded)
| id | what to fetch | size | licence | gated | used for |
|---|---|---|---|---|---|
| `Qwen/Qwen2.5-7B-Instruct` (sha a09a35458c…) | 4 safetensors shards + tokenizer/config | 15.23 GB | Apache-2.0 | no | main matrix, debate |
| `Qwen/Qwen2.5-14B-Instruct` (sha cf98f3b3bb…) | 8 shards + tokenizer/config | 29.54 GB | Apache-2.0 | no | Table 7 |
| `mistralai/Mistral-7B-Instruct-v0.3` (sha c170c708c4…) | `model-0000{1,2,3}-of-00003.safetensors` + tokenizer (skip `consolidated.safetensors`, 14.50 GB duplicate) | 14.50 GB | Apache-2.0 | no (API `gated=false`) | Mistral rows (version per pilot) |
| `mistralai/Mistral-7B-Instruct-v0.2` (optional pilot) | 3 safetensors shards (skip the .bin copies) | 14.48 GB | Apache-2.0 | no | U4 pilot |
| `mistralai/Mistral-7B-Instruct-v0.1` (optional pilot) | safetensors shards | 14.48 GB | Apache-2.0 | no | U4 pilot |
| `google-bert/bert-base-uncased` (optional) | `model.safetensors` + tokenizer | 0.44 GB | Apache-2.0 | no | RouteLLM-style router (U15) |
| `openai/gsm8k` | `main/test-00000-of-00001.parquet` (+ train for training seeds) | 0.42 MB (+2.31 MB) | MIT | no | GSM8K |
| `cais/mmlu` | `all/test-00000-of-00001.parquet` (+ `all/dev` for few-shot if used) | 3.50 MB (+0.08 MB) | MIT | no | MMLU |
| `google-research-datasets/mbpp` | `full/{train,validation,test,prompt}` parquet | ≈ 0.24 MB | CC-BY-4.0 | no | MBPP |
| `EleutherAI/hendrycks_math` | 7 configs × test (+ train) parquet | ≈ 1.9 MB test (≈ 3.0 MB train) | MIT | no | MATH |
| `HuggingFaceH4/MATH-500` (alternative) | `test.jsonl` | 0.45 MB | not declared in repo metadata (derived from MATH, MIT) | no | MATH alternative |
| `hendrycks/competition_math` | do not use | — | MIT | **disabled** (DMCA) | — |

Total for required weights ≈ 59.3 GB (Qwen7B + Qwen14B + one Mistral). Optional pilots add 29 GB.

---

## 7. Alignment templates (the "ours" column is empty)
Tolerance guide (OURS):
- **Accuracy**: |diff| ≤ 2·SE, where SE = √(p(1−p)/n). That is about 3.0 points for MATH n = 250, 2.3 for GSM8K n = 200, 4.4–4.8 for n = 100, and 13.4 for n = 50.
- **Deg**: match within ±1 on 100-task sets.
- **Save**: ±5 points absolute, since savings depend heavily on prompt lengths. The **ordering** of methods and the **zero-degradation pattern** are the primary success criteria.
- **Derived cells** (UCB, Fig. 2 and 3 from tables): exact.

### 7.1 Table 1
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Qwen2.5-7B / MATH verifier / Full / Acc | 65.2 |  |  |  |
| Qwen2.5-7B / MATH verifier / RouteLLM / Acc | 64.8 |  |  |  |
| Qwen2.5-7B / MATH verifier / RouteLLM / Deg | 1 |  |  |  |
| Qwen2.5-7B / MATH verifier / RouteLLM / Save | 14.6 |  |  |  |
| Qwen2.5-7B / MATH verifier / GraphPlanner / Acc | 65.2 |  |  |  |
| Qwen2.5-7B / MATH verifier / GraphPlanner / Deg | 1 |  |  |  |
| Qwen2.5-7B / MATH verifier / GraphPlanner / Save | 11.2 |  |  |  |
| Qwen2.5-7B / MATH verifier / AutoMix / Acc | 65.6 |  |  |  |
| Qwen2.5-7B / MATH verifier / AutoMix / Deg | 0 (no superscript) |  |  |  |
| Qwen2.5-7B / MATH verifier / AutoMix / Save | 18.3 |  |  |  |
| Qwen2.5-7B / MATH verifier / Prompt-LLM / Acc | 64.8 |  |  |  |
| Qwen2.5-7B / MATH verifier / Prompt-LLM / Deg | 1 |  |  |  |
| Qwen2.5-7B / MATH verifier / Prompt-LLM / Save | 20.5 |  |  |  |
| Qwen2.5-7B / MATH verifier / LW2S / Acc | 66.4 |  |  |  |
| Qwen2.5-7B / MATH verifier / LW2S / Deg | 0 (no superscript) |  |  |  |
| Qwen2.5-7B / MATH verifier / LW2S / Save | 25.1 |  |  |  |
| Qwen2.5-7B / MATH summarizer / Full / Acc | 65.2 |  |  |  |
| Qwen2.5-7B / MATH summarizer / RouteLLM / Acc | 64.8 |  |  |  |
| Qwen2.5-7B / MATH summarizer / RouteLLM / Deg | 1 |  |  |  |
| Qwen2.5-7B / MATH summarizer / RouteLLM / Save | 11.8 |  |  |  |
| Qwen2.5-7B / MATH summarizer / GraphPlanner / Acc | 65.2 |  |  |  |
| Qwen2.5-7B / MATH summarizer / GraphPlanner / Deg | 0 (no superscript) |  |  |  |
| Qwen2.5-7B / MATH summarizer / GraphPlanner / Save | 9.5 |  |  |  |
| Qwen2.5-7B / MATH summarizer / AutoMix / Acc | 65.2 |  |  |  |
| Qwen2.5-7B / MATH summarizer / AutoMix / Deg | 0 (no superscript) |  |  |  |
| Qwen2.5-7B / MATH summarizer / AutoMix / Save | 14.2 |  |  |  |
| Qwen2.5-7B / MATH summarizer / Prompt-LLM / Acc | 64.8 |  |  |  |
| Qwen2.5-7B / MATH summarizer / Prompt-LLM / Deg | 1 |  |  |  |
| Qwen2.5-7B / MATH summarizer / Prompt-LLM / Save | 16.5 |  |  |  |
| Qwen2.5-7B / MATH summarizer / LW2S / Acc | 65.2 |  |  |  |
| Qwen2.5-7B / MATH summarizer / LW2S / Deg | 0 (no superscript) |  |  |  |
| Qwen2.5-7B / MATH summarizer / LW2S / Save | 18.4 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / Full / Acc | 88.5 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / RouteLLM / Acc | 88.0 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / RouteLLM / Deg | 1 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / RouteLLM / Save | 12.7 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / GraphPlanner / Acc | 88.5 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / GraphPlanner / Deg | 0 (no superscript) |  |  |  |
| Qwen2.5-7B / GSM8K verifier / GraphPlanner / Save | 8.9 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / AutoMix / Acc | 88.0 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / AutoMix / Deg | 1 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / AutoMix / Save | 15.8 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / Prompt-LLM / Acc | 88.0 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / Prompt-LLM / Deg | 1 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / Prompt-LLM / Save | 19.1 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / LW2S / Acc | 88.5 |  |  |  |
| Qwen2.5-7B / GSM8K verifier / LW2S / Deg | 0 (no superscript) |  |  |  |
| Qwen2.5-7B / GSM8K verifier / LW2S / Save | 20.6 |  |  |  |
| Qwen2.5-7B / MMLU verifier / Full / Acc | 73.0 |  |  |  |
| Qwen2.5-7B / MMLU verifier / RouteLLM / Acc | 73.0 |  |  |  |
| Qwen2.5-7B / MMLU verifier / RouteLLM / Deg | 1 |  |  |  |
| Qwen2.5-7B / MMLU verifier / RouteLLM / Save | 5.8 |  |  |  |
| Qwen2.5-7B / MMLU verifier / GraphPlanner / Acc | 73.0 |  |  |  |
| Qwen2.5-7B / MMLU verifier / GraphPlanner / Deg | 1 |  |  |  |
| Qwen2.5-7B / MMLU verifier / GraphPlanner / Save | 4.3 |  |  |  |
| Qwen2.5-7B / MMLU verifier / AutoMix / Acc | 73.0 |  |  |  |
| Qwen2.5-7B / MMLU verifier / AutoMix / Deg | 1 |  |  |  |
| Qwen2.5-7B / MMLU verifier / AutoMix / Save | 7.0 |  |  |  |
| Qwen2.5-7B / MMLU verifier / Prompt-LLM / Acc | 72.0 |  |  |  |
| Qwen2.5-7B / MMLU verifier / Prompt-LLM / Deg | 1 |  |  |  |
| Qwen2.5-7B / MMLU verifier / Prompt-LLM / Save | 7.7 |  |  |  |
| Qwen2.5-7B / MMLU verifier / LW2S / Acc | 73.0 |  |  |  |
| Qwen2.5-7B / MMLU verifier / LW2S / Deg | 1 |  |  |  |
| Qwen2.5-7B / MMLU verifier / LW2S / Save | 8.6 |  |  |  |
| Qwen2.5-7B / MBPP slice0 / Full / Acc | 69.0 |  |  |  |
| Qwen2.5-7B / MBPP slice0 / RouteLLM / Acc | 68.0 |  |  |  |
| Qwen2.5-7B / MBPP slice0 / RouteLLM / Deg | 1 |  |  |  |
| Qwen2.5-7B / MBPP slice0 / RouteLLM / Save | 16.9 |  |  |  |
| Qwen2.5-7B / MBPP slice0 / GraphPlanner / Acc | 69.0 |  |  |  |
| Qwen2.5-7B / MBPP slice0 / GraphPlanner / Deg | 0 (no superscript) |  |  |  |
| Qwen2.5-7B / MBPP slice0 / GraphPlanner / Save | 13.4 |  |  |  |
| Qwen2.5-7B / MBPP slice0 / AutoMix / Acc | 69.0 |  |  |  |
| Qwen2.5-7B / MBPP slice0 / AutoMix / Deg | 0 (no superscript) |  |  |  |
| Qwen2.5-7B / MBPP slice0 / AutoMix / Save | 22.1 |  |  |  |
| Qwen2.5-7B / MBPP slice0 / Prompt-LLM / Acc | 67.0 |  |  |  |
| Qwen2.5-7B / MBPP slice0 / Prompt-LLM / Deg | 2 |  |  |  |
| Qwen2.5-7B / MBPP slice0 / Prompt-LLM / Save | 24.7 |  |  |  |
| Qwen2.5-7B / MBPP slice0 / LW2S / Acc | 70.0 |  |  |  |
| Qwen2.5-7B / MBPP slice0 / LW2S / Deg | 0 (no superscript) |  |  |  |
| Qwen2.5-7B / MBPP slice0 / LW2S / Save | 28.5 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / Full / Acc | 63.0 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / RouteLLM / Acc | 62.0 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / RouteLLM / Deg | 1 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / RouteLLM / Save | 18.5 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / GraphPlanner / Acc | 63.0 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / GraphPlanner / Deg | 0 (no superscript) |  |  |  |
| Qwen2.5-7B / MBPP slice1 / GraphPlanner / Save | 15.2 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / AutoMix / Acc | 62.0 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / AutoMix / Deg | 1 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / AutoMix / Save | 24.9 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / Prompt-LLM / Acc | 61.0 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / Prompt-LLM / Deg | 2 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / Prompt-LLM / Save | 27.0 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / LW2S / Acc | 63.0 |  |  |  |
| Qwen2.5-7B / MBPP slice1 / LW2S / Deg | 0 (no superscript) |  |  |  |
| Qwen2.5-7B / MBPP slice1 / LW2S / Save | 31.2 |  |  |  |
| Mistral-7B / MATH verifier / Full / Acc | 12.8 |  |  |  |
| Mistral-7B / MATH verifier / RouteLLM / Acc | 12.4 |  |  |  |
| Mistral-7B / MATH verifier / RouteLLM / Deg | 1 |  |  |  |
| Mistral-7B / MATH verifier / RouteLLM / Save | 11.3 |  |  |  |
| Mistral-7B / MATH verifier / GraphPlanner / Acc | 12.8 |  |  |  |
| Mistral-7B / MATH verifier / GraphPlanner / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MATH verifier / GraphPlanner / Save | 8.8 |  |  |  |
| Mistral-7B / MATH verifier / AutoMix / Acc | 12.6 |  |  |  |
| Mistral-7B / MATH verifier / AutoMix / Deg | 1 |  |  |  |
| Mistral-7B / MATH verifier / AutoMix / Save | 14.6 |  |  |  |
| Mistral-7B / MATH verifier / Prompt-LLM / Acc | 12.2 |  |  |  |
| Mistral-7B / MATH verifier / Prompt-LLM / Deg | 1 |  |  |  |
| Mistral-7B / MATH verifier / Prompt-LLM / Save | 17.0 |  |  |  |
| Mistral-7B / MATH verifier / LW2S / Acc | 12.8 |  |  |  |
| Mistral-7B / MATH verifier / LW2S / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MATH verifier / LW2S / Save | 19.1 |  |  |  |
| Mistral-7B / MATH summarizer / Full / Acc | 12.8 |  |  |  |
| Mistral-7B / MATH summarizer / RouteLLM / Acc | 12.8 |  |  |  |
| Mistral-7B / MATH summarizer / RouteLLM / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MATH summarizer / RouteLLM / Save | 12.9 |  |  |  |
| Mistral-7B / MATH summarizer / GraphPlanner / Acc | 13.0 |  |  |  |
| Mistral-7B / MATH summarizer / GraphPlanner / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MATH summarizer / GraphPlanner / Save | 10.4 |  |  |  |
| Mistral-7B / MATH summarizer / AutoMix / Acc | 13.2 |  |  |  |
| Mistral-7B / MATH summarizer / AutoMix / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MATH summarizer / AutoMix / Save | 16.3 |  |  |  |
| Mistral-7B / MATH summarizer / Prompt-LLM / Acc | 12.4 |  |  |  |
| Mistral-7B / MATH summarizer / Prompt-LLM / Deg | 1 |  |  |  |
| Mistral-7B / MATH summarizer / Prompt-LLM / Save | 18.6 |  |  |  |
| Mistral-7B / MATH summarizer / LW2S / Acc | 14.0 |  |  |  |
| Mistral-7B / MATH summarizer / LW2S / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MATH summarizer / LW2S / Save | 21.8 |  |  |  |
| Mistral-7B / GSM8K verifier / Full / Acc | 39.5 |  |  |  |
| Mistral-7B / GSM8K verifier / RouteLLM / Acc | 38.7 |  |  |  |
| Mistral-7B / GSM8K verifier / RouteLLM / Deg | 1 |  |  |  |
| Mistral-7B / GSM8K verifier / RouteLLM / Save | 13.6 |  |  |  |
| Mistral-7B / GSM8K verifier / GraphPlanner / Acc | 39.1 |  |  |  |
| Mistral-7B / GSM8K verifier / GraphPlanner / Deg | 1 |  |  |  |
| Mistral-7B / GSM8K verifier / GraphPlanner / Save | 10.7 |  |  |  |
| Mistral-7B / GSM8K verifier / AutoMix / Acc | 39.0 |  |  |  |
| Mistral-7B / GSM8K verifier / AutoMix / Deg | 1 |  |  |  |
| Mistral-7B / GSM8K verifier / AutoMix / Save | 17.5 |  |  |  |
| Mistral-7B / GSM8K verifier / Prompt-LLM / Acc | 38.3 |  |  |  |
| Mistral-7B / GSM8K verifier / Prompt-LLM / Deg | 1 |  |  |  |
| Mistral-7B / GSM8K verifier / Prompt-LLM / Save | 20.1 |  |  |  |
| Mistral-7B / GSM8K verifier / LW2S / Acc | 39.5 |  |  |  |
| Mistral-7B / GSM8K verifier / LW2S / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / GSM8K verifier / LW2S / Save | 22.2 |  |  |  |
| Mistral-7B / MMLU verifier / Full / Acc | 55.0 |  |  |  |
| Mistral-7B / MMLU verifier / RouteLLM / Acc | 54.6 |  |  |  |
| Mistral-7B / MMLU verifier / RouteLLM / Deg | 1 |  |  |  |
| Mistral-7B / MMLU verifier / RouteLLM / Save | 15.7 |  |  |  |
| Mistral-7B / MMLU verifier / GraphPlanner / Acc | 55.4 |  |  |  |
| Mistral-7B / MMLU verifier / GraphPlanner / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MMLU verifier / GraphPlanner / Save | 12.1 |  |  |  |
| Mistral-7B / MMLU verifier / AutoMix / Acc | 55.8 |  |  |  |
| Mistral-7B / MMLU verifier / AutoMix / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MMLU verifier / AutoMix / Save | 19.2 |  |  |  |
| Mistral-7B / MMLU verifier / Prompt-LLM / Acc | 54.2 |  |  |  |
| Mistral-7B / MMLU verifier / Prompt-LLM / Deg | 1 |  |  |  |
| Mistral-7B / MMLU verifier / Prompt-LLM / Save | 22.4 |  |  |  |
| Mistral-7B / MMLU verifier / LW2S / Acc | 57.2 |  |  |  |
| Mistral-7B / MMLU verifier / LW2S / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MMLU verifier / LW2S / Save | 25.3 |  |  |  |
| Mistral-7B / MBPP slice0 / Full / Acc | 28.0 |  |  |  |
| Mistral-7B / MBPP slice0 / RouteLLM / Acc | 28.0 |  |  |  |
| Mistral-7B / MBPP slice0 / RouteLLM / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MBPP slice0 / RouteLLM / Save | 14.1 |  |  |  |
| Mistral-7B / MBPP slice0 / GraphPlanner / Acc | 29.0 |  |  |  |
| Mistral-7B / MBPP slice0 / GraphPlanner / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MBPP slice0 / GraphPlanner / Save | 11.5 |  |  |  |
| Mistral-7B / MBPP slice0 / AutoMix / Acc | 30.0 |  |  |  |
| Mistral-7B / MBPP slice0 / AutoMix / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MBPP slice0 / AutoMix / Save | 18.3 |  |  |  |
| Mistral-7B / MBPP slice0 / Prompt-LLM / Acc | 27.0 |  |  |  |
| Mistral-7B / MBPP slice0 / Prompt-LLM / Deg | 1 |  |  |  |
| Mistral-7B / MBPP slice0 / Prompt-LLM / Save | 21.0 |  |  |  |
| Mistral-7B / MBPP slice0 / LW2S / Acc | 32.0 |  |  |  |
| Mistral-7B / MBPP slice0 / LW2S / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MBPP slice0 / LW2S / Save | 23.7 |  |  |  |
| Mistral-7B / MBPP slice1 / Full / Acc | 25.0 |  |  |  |
| Mistral-7B / MBPP slice1 / RouteLLM / Acc | 25.0 |  |  |  |
| Mistral-7B / MBPP slice1 / RouteLLM / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MBPP slice1 / RouteLLM / Save | 14.5 |  |  |  |
| Mistral-7B / MBPP slice1 / GraphPlanner / Acc | 26.0 |  |  |  |
| Mistral-7B / MBPP slice1 / GraphPlanner / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MBPP slice1 / GraphPlanner / Save | 11.8 |  |  |  |
| Mistral-7B / MBPP slice1 / AutoMix / Acc | 28.0 |  |  |  |
| Mistral-7B / MBPP slice1 / AutoMix / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MBPP slice1 / AutoMix / Save | 18.6 |  |  |  |
| Mistral-7B / MBPP slice1 / Prompt-LLM / Acc | 24.0 |  |  |  |
| Mistral-7B / MBPP slice1 / Prompt-LLM / Deg | 1 |  |  |  |
| Mistral-7B / MBPP slice1 / Prompt-LLM / Save | 21.4 |  |  |  |
| Mistral-7B / MBPP slice1 / LW2S / Acc | 31.0 |  |  |  |
| Mistral-7B / MBPP slice1 / LW2S / Deg | 0 (no superscript) |  |  |  |
| Mistral-7B / MBPP slice1 / LW2S / Save | 24.1 |  |  |  |

### 7.2 Table 2
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Main matrix / Qwen2.5-7B / Five-role / Tasks | 1100 |  |  |  |
| Main matrix / Qwen2.5-7B / Five-role / Traces | 6600 |  |  |  |
| Main matrix / Qwen2.5-7B / Five-role / Tokens (M) | 12.74 |  |  |  |
| Main matrix / Qwen2.5-7B / Five-role / Latency (h) | 9.02 |  |  | hardware-specific (RTX PRO 6000 vs A800); report, do not align |
| Main matrix / Qwen2.5-7B / Five-role / GPU | PRO6000 | A800 |  | by design |
| Main matrix / Qwen2.5-7B / Five-role / API | none |  |  |  |
| Model generalization / Mistral-7B / Five-role / Tasks | 1490 |  |  |  |
| Model generalization / Mistral-7B / Five-role / Traces | 8940 |  |  |  |
| Model generalization / Mistral-7B / Five-role / Tokens (M) | 20.31 |  |  |  |
| Model generalization / Mistral-7B / Five-role / Latency (h) | 14.52 |  |  | hardware-specific (RTX PRO 6000 vs A800); report, do not align |
| Model generalization / Mistral-7B / Five-role / GPU | PRO6000 | A800 |  | by design |
| Model generalization / Mistral-7B / Five-role / API | none |  |  |  |
| Scale-up diagnostic / Qwen2.5-14B / Five-role / Tasks | 250 |  |  |  |
| Scale-up diagnostic / Qwen2.5-14B / Five-role / Traces | 1500 |  |  |  |
| Scale-up diagnostic / Qwen2.5-14B / Five-role / Tokens (M) | 3.27 |  |  |  |
| Scale-up diagnostic / Qwen2.5-14B / Five-role / Latency (h) | 4.62 |  |  | hardware-specific (RTX PRO 6000 vs A800); report, do not align |
| Scale-up diagnostic / Qwen2.5-14B / Five-role / GPU | PRO6000 | A800 |  | by design |
| Scale-up diagnostic / Qwen2.5-14B / Five-role / API | none |  |  |  |
| Second workflow / Qwen2.5-7B / Debate / Tasks | 200 |  |  |  |
| Second workflow / Qwen2.5-7B / Debate / Traces | 1200 |  |  |  |
| Second workflow / Qwen2.5-7B / Debate / Tokens (M) | 3.14 |  |  |  |
| Second workflow / Qwen2.5-7B / Debate / Latency (h) | 2.90 |  |  | hardware-specific (RTX PRO 6000 vs A800); report, do not align |
| Second workflow / Qwen2.5-7B / Debate / GPU | PRO6000 | A800 |  | by design |
| Second workflow / Qwen2.5-7B / Debate / API | none |  |  |  |
| Second workflow / Qwen2.5-7B / Debate / Tasks | 250 |  |  |  |
| Second workflow / Qwen2.5-7B / Debate / Traces | 1500 |  |  |  |
| Second workflow / Qwen2.5-7B / Debate / Tokens (M) | 3.83 |  |  |  |
| Second workflow / Qwen2.5-7B / Debate / Latency (h) | 2.97 |  |  | hardware-specific (RTX PRO 6000 vs A800); report, do not align |
| Second workflow / Qwen2.5-7B / Debate / GPU | PRO6000 | A800 |  | by design |
| Second workflow / Qwen2.5-7B / Debate / API | none |  |  |  |
| Total / – / – / Tasks | 3290 |  |  |  |
| Total / – / – / Traces | 19740 |  |  |  |
| Total / – / – / Tokens (M) | 43.30 |  |  |  |
| Total / – / – / Latency (h) | 34.04 |  |  | hardware-specific (RTX PRO 6000 vs A800); report, do not align |
| Total / – / – / GPU | PRO6000 | A800 |  | by design |
| Total / – / – / API | none |  |  |  |

### 7.3 Tables 3–6 and 13 (conformance)
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| T3 Five-role / benchmarks | MATH, GSM8K, MMLU, MBPP | | | |
| T3 Five-role / backbones | Qwen2.5-7B, Mistral-7B | | | |
| T3 Scale-up / benchmarks | MATH, MMLU, MBPP | | | |
| T3 Scale-up / backbone | Qwen2.5-14B | | | |
| T3 Debate-refine / benchmark, backbone | MBPP, Qwen2.5-7B | | | |
| T4 LW2S / decision target | omit a specific future component after observing a prefix | | | conformance |
| T4 LW2S / supervision | full and single-skip traces | | | |
| T5 skip verifier / prefix | after both executors | | | |
| T5 skip verifier / emitted output | summarizer or finalizer consumes executor answers | | | |
| T5 skip summarizer / prefix | after verifier | | | |
| T5 skip summarizer / emitted output | verified answer emitted directly, same parser | | | |
| T5 two-stage MBPP / assignment | one recorded continuation per task | | | V6 |
| T6 RouteLLM / input, signal, rule | prefix features; binary skip-safe label; threshold sweep + fallback | | | U15 |
| T6 GraphPlanner / input, signal, rule | prefix + memory features; binary label; threshold sweep + fallback | | | U16 |
| T6 AutoMix / input, signal, rule | prefix confidence + action value; reward and cost; value threshold + fallback | | | U17 |
| T6 Prompt-LLM / input, signal, rule | task, prefix, candidate action; in-context judgment; probability threshold + fallback | | | U18 |
| T6 LW2S / input, signal, rule | prefix, agreement, metadata; action-specific label; source-stable threshold + guard; fallback to full or later skip | | | |
| T13 Shared wrong consensus / evidence count | observed (MMLU, Table 15, 14B MMLU) | | | number of tasks: executors agree, verifier changes to gold |
| T13 Superficial code agreement / evidence count | observed (slice1 AST, 2 degradations) | | | number of tasks: AST equal, both fail tests, verifier repairs |
| T13 Redundant late summarization / evidence count | observed (MATH summarizer, MBPP, debate) | | | number of tasks: verifier answer parsable and the summarizer adds no reward |

### 7.4 Table 7
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| MATH seed55 / fixed skip verifier / Full | 66.0 |  |  |  |
| MATH seed55 / fixed skip verifier / Acc | 70.0 |  |  |  |
| MATH seed55 / fixed skip verifier / Deg | 0 |  |  |  |
| MATH seed55 / fixed skip verifier / Save | 25.0 |  |  |  |
| MATH seed55 / executor-consensus verifier skip / Full | 66.0 |  |  |  |
| MATH seed55 / executor-consensus verifier skip / Acc | 68.0 |  |  |  |
| MATH seed55 / executor-consensus verifier skip / Deg | 0 |  |  |  |
| MATH seed55 / executor-consensus verifier skip / Save | 13.5 |  |  |  |
| MATH seed55 / fixed skip summarizer / Full | 66.0 |  |  |  |
| MATH seed55 / fixed skip summarizer / Acc | 66.0 |  |  |  |
| MATH seed55 / fixed skip summarizer / Deg | 0 |  |  |  |
| MATH seed55 / fixed skip summarizer / Save | 17.2 |  |  |  |
| MMLU seed2 / fixed skip verifier / Full | 82.0 |  |  |  |
| MMLU seed2 / fixed skip verifier / Acc | 83.0 |  |  |  |
| MMLU seed2 / fixed skip verifier / Deg | 3 |  |  |  |
| MMLU seed2 / fixed skip verifier / Save | 23.6 |  |  |  |
| MMLU seed2 / executor-consensus verifier skip / Full | 82.0 |  |  |  |
| MMLU seed2 / executor-consensus verifier skip / Acc | 84.0 |  |  |  |
| MMLU seed2 / executor-consensus verifier skip / Deg | 2 |  |  |  |
| MMLU seed2 / executor-consensus verifier skip / Save | 22.0 |  |  |  |
| MBPP slice1 / fixed skip verifier / Full | 69.0 |  |  |  |
| MBPP slice1 / fixed skip verifier / Acc | 70.0 |  |  |  |
| MBPP slice1 / fixed skip verifier / Deg | 0 |  |  |  |
| MBPP slice1 / fixed skip verifier / Save | 24.5 |  |  |  |
| MBPP slice1 / fixed skip summarizer / Full | 69.0 |  |  |  |
| MBPP slice1 / fixed skip summarizer / Acc | 72.0 |  |  |  |
| MBPP slice1 / fixed skip summarizer / Deg | 1 |  |  |  |
| MBPP slice1 / fixed skip summarizer / Save | 17.0 |  |  |  |

### 7.5 Table 8
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Full workflow / Full | 67.0 |  |  |  |
| Full workflow / Acc | 67.0 |  |  |  |
| Full workflow / Deg | 0 |  |  |  |
| Full workflow / Save | 0.00 |  |  |  |
| LW2S after executors / Full | 67.0 |  |  |  |
| LW2S after executors / Acc | 68.0 |  |  |  |
| LW2S after executors / Deg | 0 |  |  |  |
| LW2S after executors / Save | 16.65 |  |  |  |
| LW2S after verifier / Full | 67.0 |  |  |  |
| LW2S after verifier / Acc | 68.0 |  |  |  |
| LW2S after verifier / Deg | 0 |  |  |  |
| LW2S after verifier / Save | 16.65 |  |  |  |
| Hindsight reward-improving skip / Full | 67.0 |  |  |  |
| Hindsight reward-improving skip / Acc | 69.0 |  |  |  |
| Hindsight reward-improving skip / Deg | 0 |  |  |  |
| Hindsight reward-improving skip / Save | 25.79 |  |  |  |
| Fixed skip verifier / Full | 67.0 |  |  |  |
| Fixed skip verifier / Acc | 67.0 |  |  |  |
| Fixed skip verifier / Deg | 0 |  |  |  |
| Fixed skip verifier / Save | 27.42 |  |  |  |
| Fixed skip summarizer / Full | 67.0 |  |  |  |
| Fixed skip summarizer / Acc | 68.0 |  |  |  |
| Fixed skip summarizer / Deg | 0 |  |  |  |
| Fixed skip summarizer / Save | 16.65 |  |  |  |
| Executor-consensus skip verifier / Full | 67.0 |  |  |  |
| Executor-consensus skip verifier / Acc | 68.0 |  |  |  |
| Executor-consensus skip verifier / Deg | 0 |  |  |  |
| Executor-consensus skip verifier / Save | 16.30 |  |  |  |
| Code-guard skip verifier / Full | 67.0 |  |  |  |
| Code-guard skip verifier / Acc | 68.0 |  |  |  |
| Code-guard skip verifier / Deg | 0 |  |  |  |
| Code-guard skip verifier / Save | 15.42 |  |  |  |

### 7.6 Table 9
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| MATH verifier / Mistral-7B / LW2S transfer / Full | 12.8 |  |  |  |
| MATH verifier / Mistral-7B / LW2S transfer / Acc | 12.8 |  |  |  |
| MATH verifier / Mistral-7B / LW2S transfer / Deg | 0 |  |  |  |
| MATH verifier / Mistral-7B / LW2S transfer / UCB95 | 1.5 |  |  |  |
| MATH verifier / Mistral-7B / LW2S transfer / Save | 19.1 |  |  |  |
| MATH verifier / Qwen2.5-7B / LW2S final / Full | 65.2 |  |  |  |
| MATH verifier / Qwen2.5-7B / LW2S final / Acc | 66.4 |  |  |  |
| MATH verifier / Qwen2.5-7B / LW2S final / Deg | 0 |  |  |  |
| MATH verifier / Qwen2.5-7B / LW2S final / UCB95 | 1.5 |  |  |  |
| MATH verifier / Qwen2.5-7B / LW2S final / Save | 25.1 |  |  |  |
| MATH verifier / Qwen2.5-7B / Full workflow / Full | 65.2 |  |  |  |
| MATH verifier / Qwen2.5-7B / Full workflow / Acc | 65.2 |  |  |  |
| MATH verifier / Qwen2.5-7B / Full workflow / Deg | 0 |  |  |  |
| MATH verifier / Qwen2.5-7B / Full workflow / UCB95 | 1.5 |  |  |  |
| MATH verifier / Qwen2.5-7B / Full workflow / Save | 0.0 |  |  |  |
| MATH summarizer / Mistral-7B / LW2S transfer / Full | 12.8 |  |  |  |
| MATH summarizer / Mistral-7B / LW2S transfer / Acc | 14.0 |  |  |  |
| MATH summarizer / Mistral-7B / LW2S transfer / Deg | 0 |  |  |  |
| MATH summarizer / Mistral-7B / LW2S transfer / UCB95 | 1.5 |  |  |  |
| MATH summarizer / Mistral-7B / LW2S transfer / Save | 21.8 |  |  |  |
| MATH summarizer / Qwen2.5-7B / LW2S final / Full | 65.2 |  |  |  |
| MATH summarizer / Qwen2.5-7B / LW2S final / Acc | 65.2 |  |  |  |
| MATH summarizer / Qwen2.5-7B / LW2S final / Deg | 0 |  |  |  |
| MATH summarizer / Qwen2.5-7B / LW2S final / UCB95 | 1.5 |  |  |  |
| MATH summarizer / Qwen2.5-7B / LW2S final / Save | 18.4 |  |  |  |
| MATH summarizer / Qwen2.5-7B / Full workflow / Full | 65.2 |  |  |  |
| MATH summarizer / Qwen2.5-7B / Full workflow / Acc | 65.2 |  |  |  |
| MATH summarizer / Qwen2.5-7B / Full workflow / Deg | 0 |  |  |  |
| MATH summarizer / Qwen2.5-7B / Full workflow / UCB95 | 1.5 |  |  |  |
| MATH summarizer / Qwen2.5-7B / Full workflow / Save | 0.0 |  |  |  |
| GSM8K verifier / Mistral-7B / LW2S transfer / Full | 39.5 |  |  |  |
| GSM8K verifier / Mistral-7B / LW2S transfer / Acc | 39.5 |  |  |  |
| GSM8K verifier / Mistral-7B / LW2S transfer / Deg | 0 |  |  |  |
| GSM8K verifier / Mistral-7B / LW2S transfer / UCB95 | 1.9 |  |  |  |
| GSM8K verifier / Mistral-7B / LW2S transfer / Save | 22.2 |  |  |  |
| GSM8K verifier / Qwen2.5-7B / LW2S final / Full | 88.5 |  |  |  |
| GSM8K verifier / Qwen2.5-7B / LW2S final / Acc | 88.5 |  |  |  |
| GSM8K verifier / Qwen2.5-7B / LW2S final / Deg | 0 |  |  |  |
| GSM8K verifier / Qwen2.5-7B / LW2S final / UCB95 | 1.9 |  |  |  |
| GSM8K verifier / Qwen2.5-7B / LW2S final / Save | 20.6 |  |  |  |
| GSM8K verifier / Qwen2.5-7B / Full workflow / Full | 88.5 |  |  |  |
| GSM8K verifier / Qwen2.5-7B / Full workflow / Acc | 88.5 |  |  |  |
| GSM8K verifier / Qwen2.5-7B / Full workflow / Deg | 0 |  |  |  |
| GSM8K verifier / Qwen2.5-7B / Full workflow / UCB95 | 1.9 |  |  |  |
| GSM8K verifier / Qwen2.5-7B / Full workflow / Save | 0.0 |  |  |  |
| MMLU verifier / Mistral-7B / LW2S transfer / Full | 55.0 |  |  |  |
| MMLU verifier / Mistral-7B / LW2S transfer / Acc | 57.2 |  |  |  |
| MMLU verifier / Mistral-7B / LW2S transfer / Deg | 0 |  |  |  |
| MMLU verifier / Mistral-7B / LW2S transfer / UCB95 | 1.3 |  |  |  |
| MMLU verifier / Mistral-7B / LW2S transfer / Save | 25.3 |  |  |  |
| MMLU verifier / Qwen2.5-7B / LW2S final / Full | 73.0 |  |  |  |
| MMLU verifier / Qwen2.5-7B / LW2S final / Acc | 73.0 |  |  |  |
| MMLU verifier / Qwen2.5-7B / LW2S final / Deg | 1 |  |  |  |
| MMLU verifier / Qwen2.5-7B / LW2S final / UCB95 | 5.4 |  |  |  |
| MMLU verifier / Qwen2.5-7B / LW2S final / Save | 8.6 |  |  |  |
| MMLU verifier / Qwen2.5-7B / Full workflow / Full | 73.0 |  |  |  |
| MMLU verifier / Qwen2.5-7B / Full workflow / Acc | 73.0 |  |  |  |
| MMLU verifier / Qwen2.5-7B / Full workflow / Deg | 0 |  |  |  |
| MMLU verifier / Qwen2.5-7B / Full workflow / UCB95 | 3.7 |  |  |  |
| MMLU verifier / Qwen2.5-7B / Full workflow / Save | 0.0 |  |  |  |
| MBPP slice0 two-stage / Mistral-7B / LW2S transfer / Full | 28.0 |  |  |  |
| MBPP slice0 two-stage / Mistral-7B / LW2S transfer / Acc | 32.0 |  |  |  |
| MBPP slice0 two-stage / Mistral-7B / LW2S transfer / Deg | 0 |  |  |  |
| MBPP slice0 two-stage / Mistral-7B / LW2S transfer / UCB95 | 3.7 |  |  |  |
| MBPP slice0 two-stage / Mistral-7B / LW2S transfer / Save | 23.7 |  |  |  |
| MBPP slice0 two-stage / Qwen2.5-7B / LW2S final / Full | 69.0 |  |  |  |
| MBPP slice0 two-stage / Qwen2.5-7B / LW2S final / Acc | 70.0 |  |  |  |
| MBPP slice0 two-stage / Qwen2.5-7B / LW2S final / Deg | 0 |  |  |  |
| MBPP slice0 two-stage / Qwen2.5-7B / LW2S final / UCB95 | 3.7 |  |  |  |
| MBPP slice0 two-stage / Qwen2.5-7B / LW2S final / Save | 28.5 |  |  |  |
| MBPP slice0 two-stage / Qwen2.5-7B / Full workflow / Full | 69.0 |  |  |  |
| MBPP slice0 two-stage / Qwen2.5-7B / Full workflow / Acc | 69.0 |  |  |  |
| MBPP slice0 two-stage / Qwen2.5-7B / Full workflow / Deg | 0 |  |  |  |
| MBPP slice0 two-stage / Qwen2.5-7B / Full workflow / UCB95 | 3.7 |  |  |  |
| MBPP slice0 two-stage / Qwen2.5-7B / Full workflow / Save | 0.0 |  |  |  |
| MBPP slice1 two-stage / Mistral-7B / LW2S transfer / Full | 25.0 |  |  |  |
| MBPP slice1 two-stage / Mistral-7B / LW2S transfer / Acc | 31.0 |  |  |  |
| MBPP slice1 two-stage / Mistral-7B / LW2S transfer / Deg | 0 |  |  |  |
| MBPP slice1 two-stage / Mistral-7B / LW2S transfer / UCB95 | 3.7 |  |  |  |
| MBPP slice1 two-stage / Mistral-7B / LW2S transfer / Save | 24.1 |  |  |  |
| MBPP slice1 two-stage / Qwen2.5-7B / LW2S final / Full | 63.0 |  |  |  |
| MBPP slice1 two-stage / Qwen2.5-7B / LW2S final / Acc | 63.0 |  |  |  |
| MBPP slice1 two-stage / Qwen2.5-7B / LW2S final / Deg | 0 |  |  |  |
| MBPP slice1 two-stage / Qwen2.5-7B / LW2S final / UCB95 | 3.7 |  |  |  |
| MBPP slice1 two-stage / Qwen2.5-7B / LW2S final / Save | 31.2 |  |  |  |
| MBPP slice1 two-stage / Qwen2.5-7B / Full workflow / Full | 63.0 |  |  |  |
| MBPP slice1 two-stage / Qwen2.5-7B / Full workflow / Acc | 63.0 |  |  |  |
| MBPP slice1 two-stage / Qwen2.5-7B / Full workflow / Deg | 0 |  |  |  |
| MBPP slice1 two-stage / Qwen2.5-7B / Full workflow / UCB95 | 3.7 |  |  |  |
| MBPP slice1 two-stage / Qwen2.5-7B / Full workflow / Save | 0.0 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / LW2S after exec. / Full | 67.0 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / LW2S after exec. / Acc | 68.0 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / LW2S after exec. / Deg | 0 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / LW2S after exec. / UCB95 | 3.7 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / LW2S after exec. / Save | 16.7 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / LW2S after verif. / Full | 67.0 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / LW2S after verif. / Acc | 68.0 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / LW2S after verif. / Deg | 0 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / LW2S after verif. / UCB95 | 3.7 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / LW2S after verif. / Save | 16.7 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / Full workflow / Full | 67.0 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / Full workflow / Acc | 67.0 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / Full workflow / Deg | 0 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / Full workflow / UCB95 | 3.7 |  |  |  |
| MBPP debate-refine / Qwen2.5-7B / Full workflow / Save | 0.0 |  |  |  |

### 7.7 Table 10
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| MATH summarizer / cal. n | 140 |  |  |  |
| MATH summarizer / τ | 0.95 |  |  |  |
| MATH summarizer / Deg | 0 |  |  |  |
| MATH summarizer / UCB80 | 0.5 |  |  |  |
| MATH summarizer / Cal. saving | 10.5 |  |  |  |
| GSM8K verifier / cal. n | 50 |  |  |  |
| GSM8K verifier / τ | 0.00 |  |  |  |
| GSM8K verifier / Deg | 0 |  |  |  |
| GSM8K verifier / UCB80 | 1.4 |  |  |  |
| GSM8K verifier / Cal. saving | 26.2 |  |  |  |
| MBPP verifier / cal. n | 150 |  |  |  |
| MBPP verifier / τ | 1.00 |  |  |  |
| MBPP verifier / Deg | 0 |  |  |  |
| MBPP verifier / UCB80 | 0.5 |  |  |  |
| MBPP verifier / Cal. saving | 24.5 |  |  |  |
| MBPP summarizer / cal. n | 150 |  |  |  |
| MBPP summarizer / τ | 0.00 |  |  |  |
| MBPP summarizer / Deg | 0 |  |  |  |
| MBPP summarizer / UCB80 | 0.5 |  |  |  |
| MBPP summarizer / Cal. saving | 16.6 |  |  |  |

### 7.8 Table 11
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| MATH verifier / n | 250 |  |  |  |
| MATH verifier / Selected | 250 |  |  |  |
| MATH verifier / Deg | 0 |  |  |  |
| MATH verifier / UCB95 | 1.5 |  |  |  |
| MATH verifier / Save | 25.1 |  |  |  |
| MATH summarizer / n | 250 |  |  |  |
| MATH summarizer / Selected | 250 |  |  |  |
| MATH summarizer / Deg | 0 |  |  |  |
| MATH summarizer / UCB95 | 1.5 |  |  |  |
| MATH summarizer / Save | 18.4 |  |  |  |
| GSM8K verifier / n | 200 |  |  |  |
| GSM8K verifier / Selected | 173 |  |  |  |
| GSM8K verifier / Deg | 0 |  |  |  |
| GSM8K verifier / UCB95 | 1.9 |  |  |  |
| GSM8K verifier / Save | 20.6 |  |  |  |
| MMLU verifier / n | 100 |  |  |  |
| MMLU verifier / Selected | 100 |  |  |  |
| MMLU verifier / Deg | 1 |  |  |  |
| MMLU verifier / UCB95 | 5.4 |  |  |  |
| MMLU verifier / Save | 8.6 |  |  |  |
| MBPP slice0 / n | 100 |  |  |  |
| MBPP slice0 / Selected | 100 |  |  |  |
| MBPP slice0 / Deg | 0 |  |  |  |
| MBPP slice0 / UCB95 | 3.7 |  |  |  |
| MBPP slice0 / Save | 28.5 |  |  |  |
| MBPP slice1 / n | 100 |  |  |  |
| MBPP slice1 / Selected | 100 |  |  |  |
| MBPP slice1 / Deg | 0 |  |  |  |
| MBPP slice1 / UCB95 | 3.7 |  |  |  |
| MBPP slice1 / Save | 31.2 |  |  |  |

### 7.9 Table 12
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| MBPP slice0 / RouteLLM / Full | 69.0 |  |  |  |
| MBPP slice0 / RouteLLM / Acc | 68.0 |  |  |  |
| MBPP slice0 / RouteLLM / Deg | 1 |  |  |  |
| MBPP slice0 / RouteLLM / n_v | – |  |  | – = unreported in paper; fill ours anyway |
| MBPP slice0 / RouteLLM / n_s | – |  |  | – = unreported in paper; fill ours anyway |
| MBPP slice0 / RouteLLM / Save | 16.9 |  |  |  |
| MBPP slice0 / GraphPlanner / Full | 69.0 |  |  |  |
| MBPP slice0 / GraphPlanner / Acc | 69.0 |  |  |  |
| MBPP slice0 / GraphPlanner / Deg | 0 |  |  |  |
| MBPP slice0 / GraphPlanner / n_v | – |  |  | – = unreported in paper; fill ours anyway |
| MBPP slice0 / GraphPlanner / n_s | – |  |  | – = unreported in paper; fill ours anyway |
| MBPP slice0 / GraphPlanner / Save | 13.4 |  |  |  |
| MBPP slice0 / AutoMix / Full | 69.0 |  |  |  |
| MBPP slice0 / AutoMix / Acc | 69.0 |  |  |  |
| MBPP slice0 / AutoMix / Deg | 0 |  |  |  |
| MBPP slice0 / AutoMix / n_v | – |  |  | – = unreported in paper; fill ours anyway |
| MBPP slice0 / AutoMix / n_s | – |  |  | – = unreported in paper; fill ours anyway |
| MBPP slice0 / AutoMix / Save | 22.1 |  |  |  |
| MBPP slice0 / Fixed skip verifier / Full | 69.0 |  |  |  |
| MBPP slice0 / Fixed skip verifier / Acc | 70.0 |  |  |  |
| MBPP slice0 / Fixed skip verifier / Deg | 0 |  |  |  |
| MBPP slice0 / Fixed skip verifier / n_v | 100 |  |  |  |
| MBPP slice0 / Fixed skip verifier / n_s | 0 |  |  |  |
| MBPP slice0 / Fixed skip verifier / Save | 24.2 |  |  |  |
| MBPP slice0 / Fixed skip summarizer / Full | 69.0 |  |  |  |
| MBPP slice0 / Fixed skip summarizer / Acc | 69.0 |  |  |  |
| MBPP slice0 / Fixed skip summarizer / Deg | 0 |  |  |  |
| MBPP slice0 / Fixed skip summarizer / n_v | 0 |  |  |  |
| MBPP slice0 / Fixed skip summarizer / n_s | 100 |  |  |  |
| MBPP slice0 / Fixed skip summarizer / Save | 16.3 |  |  |  |
| MBPP slice0 / LW2S (ours) / Full | 69.0 |  |  |  |
| MBPP slice0 / LW2S (ours) / Acc | 70.0 |  |  |  |
| MBPP slice0 / LW2S (ours) / Deg | 0 |  |  |  |
| MBPP slice0 / LW2S (ours) / n_v | 69 |  |  |  |
| MBPP slice0 / LW2S (ours) / n_s | 31 |  |  |  |
| MBPP slice0 / LW2S (ours) / Save | 28.5 |  |  |  |
| MBPP slice1 / RouteLLM / Full | 63.0 |  |  |  |
| MBPP slice1 / RouteLLM / Acc | 62.0 |  |  |  |
| MBPP slice1 / RouteLLM / Deg | 1 |  |  |  |
| MBPP slice1 / RouteLLM / n_v | – |  |  | – = unreported in paper; fill ours anyway |
| MBPP slice1 / RouteLLM / n_s | – |  |  | – = unreported in paper; fill ours anyway |
| MBPP slice1 / RouteLLM / Save | 18.5 |  |  |  |
| MBPP slice1 / GraphPlanner / Full | 63.0 |  |  |  |
| MBPP slice1 / GraphPlanner / Acc | 63.0 |  |  |  |
| MBPP slice1 / GraphPlanner / Deg | 0 |  |  |  |
| MBPP slice1 / GraphPlanner / n_v | – |  |  | – = unreported in paper; fill ours anyway |
| MBPP slice1 / GraphPlanner / n_s | – |  |  | – = unreported in paper; fill ours anyway |
| MBPP slice1 / GraphPlanner / Save | 15.2 |  |  |  |
| MBPP slice1 / AutoMix / Full | 63.0 |  |  |  |
| MBPP slice1 / AutoMix / Acc | 62.0 |  |  |  |
| MBPP slice1 / AutoMix / Deg | 1 |  |  |  |
| MBPP slice1 / AutoMix / n_v | – |  |  | – = unreported in paper; fill ours anyway |
| MBPP slice1 / AutoMix / n_s | – |  |  | – = unreported in paper; fill ours anyway |
| MBPP slice1 / AutoMix / Save | 24.9 |  |  |  |
| MBPP slice1 / Fixed skip verifier / Full | 63.0 |  |  |  |
| MBPP slice1 / Fixed skip verifier / Acc | 61.0 |  |  |  |
| MBPP slice1 / Fixed skip verifier / Deg | 2 |  |  |  |
| MBPP slice1 / Fixed skip verifier / n_v | 100 |  |  |  |
| MBPP slice1 / Fixed skip verifier / n_s | 0 |  |  |  |
| MBPP slice1 / Fixed skip verifier / Save | 25.1 |  |  |  |
| MBPP slice1 / Fixed skip summarizer / Full | 63.0 |  |  |  |
| MBPP slice1 / Fixed skip summarizer / Acc | 63.0 |  |  |  |
| MBPP slice1 / Fixed skip summarizer / Deg | 0 |  |  |  |
| MBPP slice1 / Fixed skip summarizer / n_v | 0 |  |  |  |
| MBPP slice1 / Fixed skip summarizer / n_s | 100 |  |  |  |
| MBPP slice1 / Fixed skip summarizer / Save | 17.0 |  |  |  |
| MBPP slice1 / LW2S (ours) / Full | 63.0 |  |  |  |
| MBPP slice1 / LW2S (ours) / Acc | 63.0 |  |  |  |
| MBPP slice1 / LW2S (ours) / Deg | 0 |  |  |  |
| MBPP slice1 / LW2S (ours) / n_v | 57 |  |  |  |
| MBPP slice1 / LW2S (ours) / n_s | 43 |  |  |  |
| MBPP slice1 / LW2S (ours) / Save | 31.2 |  |  |  |

### 7.10 Table 14
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| slice0 / both executors pass / Full | 69.0 |  |  |  |
| slice0 / both executors pass / Acc | 70.0 |  |  |  |
| slice0 / both executors pass / Deg | 0 |  |  |  |
| slice0 / both executors pass / Selected | 69 |  |  |  |
| slice0 / Executor AST equality / Full | 69.0 |  |  |  |
| slice0 / Executor AST equality / Acc | 70.0 |  |  |  |
| slice0 / Executor AST equality / Deg | 0 |  |  |  |
| slice0 / Executor AST equality / Selected | 93 |  |  |  |
| slice0 / both pass + AST / Full | 69.0 |  |  |  |
| slice0 / both pass + AST / Acc | 70.0 |  |  |  |
| slice0 / both pass + AST / Deg | 0 |  |  |  |
| slice0 / both pass + AST / Selected | 65 |  |  |  |
| slice0 / verifier passes tests / Full | 69.0 |  |  |  |
| slice0 / verifier passes tests / Acc | 69.0 |  |  |  |
| slice0 / verifier passes tests / Deg | 0 |  |  |  |
| slice0 / verifier passes tests / Selected | 69 |  |  |  |
| slice0 / verifier/summarizer AST (hindsight) / Full | 69.0 |  |  |  |
| slice0 / verifier/summarizer AST (hindsight) / Acc | 69.0 |  |  |  |
| slice0 / verifier/summarizer AST (hindsight) / Deg | 0 |  |  |  |
| slice0 / verifier/summarizer AST (hindsight) / Selected | 99 |  |  |  |
| slice1 / both executors pass / Full | 63.0 |  |  |  |
| slice1 / both executors pass / Acc | 63.0 |  |  |  |
| slice1 / both executors pass / Deg | 0 |  |  |  |
| slice1 / both executors pass / Selected | 58 |  |  |  |
| slice1 / Executor AST equality / Full | 63.0 |  |  |  |
| slice1 / Executor AST equality / Acc | 61.0 |  |  |  |
| slice1 / Executor AST equality / Deg | 2 |  |  |  |
| slice1 / Executor AST equality / Selected | 94 |  |  |  |
| slice1 / both pass + AST / Full | 63.0 |  |  |  |
| slice1 / both pass + AST / Acc | 63.0 |  |  |  |
| slice1 / both pass + AST / Deg | 0 |  |  |  |
| slice1 / both pass + AST / Selected | 58 |  |  |  |
| slice1 / verifier passes tests / Full | 63.0 |  |  |  |
| slice1 / verifier passes tests / Acc | 63.0 |  |  |  |
| slice1 / verifier passes tests / Deg | 0 |  |  |  |
| slice1 / verifier passes tests / Selected | 63 |  |  |  |
| slice1 / verifier/summarizer AST (hindsight) / Full | 63.0 |  |  |  |
| slice1 / verifier/summarizer AST (hindsight) / Acc | 63.0 |  |  |  |
| slice1 / verifier/summarizer AST (hindsight) / Deg | 0 |  |  |  |
| slice1 / verifier/summarizer AST (hindsight) / Selected | 100 |  |  |  |

### 7.11 Table 15
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| mmlu_test_13860 / Example | mmlu_test_13860 |  |  |  |
| mmlu_test_13860 / Subject | virology |  |  |  |
| mmlu_test_13860 / Short prompt cue | What is a virus pandemic? |  |  |  |
| mmlu_test_13860 / Failure signal | executor consensus A/A |  |  |  |
| mmlu_test_13860 / Skip | A |  |  |  |
| mmlu_test_13860 / Verifier | C |  |  |  |
| mmlu_test_13860 / Gold | C |  |  |  |

### 7.12 Figures 2 and 3
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Fig2 / Full / x mean saving | 0.00 |  |  | derived from Table 1 Qwen rows (not printed in paper) |
| Fig2 / Full / y degraded settings | 0 |  |  | derived from Table 1 Qwen rows |
| Fig2 / RouteLLM / x mean saving | 13.38 |  |  | derived from Table 1 Qwen rows (not printed in paper) |
| Fig2 / RouteLLM / y degraded settings | 6 |  |  | derived from Table 1 Qwen rows |
| Fig2 / GraphPlanner / x mean saving | 10.42 |  |  | derived from Table 1 Qwen rows (not printed in paper) |
| Fig2 / GraphPlanner / y degraded settings | 2 |  |  | derived from Table 1 Qwen rows |
| Fig2 / AutoMix / x mean saving | 17.05 |  |  | derived from Table 1 Qwen rows (not printed in paper) |
| Fig2 / AutoMix / y degraded settings | 3 |  |  | derived from Table 1 Qwen rows |
| Fig2 / Prompt-LLM / x mean saving | 19.25 |  |  | derived from Table 1 Qwen rows (not printed in paper) |
| Fig2 / Prompt-LLM / y degraded settings | 6 |  |  | derived from Table 1 Qwen rows |
| Fig2 / LW2S / x mean saving | 22.07 |  |  | derived from Table 1 Qwen rows (not printed in paper) |
| Fig2 / LW2S / y degraded settings | 1 |  |  | derived from Table 1 Qwen rows |
| Fig3a / MATH verifier / bar Save | 25.1 |  |  | = Table 11 |
| Fig3a / MATH verifier / label Selected | 250 |  |  | = Table 11 |
| Fig3a / MATH verifier / dot UCB95 | 1.5 |  |  | = Table 11 |
| Fig3a / MATH summarizer / bar Save | 18.4 |  |  | = Table 11 |
| Fig3a / MATH summarizer / label Selected | 250 |  |  | = Table 11 |
| Fig3a / MATH summarizer / dot UCB95 | 1.5 |  |  | = Table 11 |
| Fig3a / GSM8K verifier / bar Save | 20.6 |  |  | = Table 11 |
| Fig3a / GSM8K verifier / label Selected | 173 |  |  | = Table 11 |
| Fig3a / GSM8K verifier / dot UCB95 | 1.9 |  |  | = Table 11 |
| Fig3a / MMLU verifier / bar Save | 8.6 |  |  | = Table 11 |
| Fig3a / MMLU verifier / label Selected | 100 |  |  | = Table 11 |
| Fig3a / MMLU verifier / dot UCB95 | 5.4 |  |  | = Table 11 |
| Fig3a / MBPP slice0 / bar Save | 28.5 |  |  | = Table 11 |
| Fig3a / MBPP slice0 / label Selected | 100 |  |  | = Table 11 |
| Fig3a / MBPP slice0 / dot UCB95 | 3.7 |  |  | = Table 11 |
| Fig3a / MBPP slice1 / bar Save | 31.2 |  |  | = Table 11 |
| Fig3a / MBPP slice1 / label Selected | 100 |  |  | = Table 11 |
| Fig3a / MBPP slice1 / dot UCB95 | 3.7 |  |  | = Table 11 |
| Fig3b / MBPP slice0 / Fixed V Save | 24.2 |  |  | = Table 12 |
| Fig3b / MBPP slice0 / Fixed S Save | 16.3 |  |  | = Table 12 |
| Fig3b / MBPP slice0 / LW2S Save | 28.5 |  |  | = Table 12 |
| Fig3b / MBPP slice1 / Fixed V Save | 25.1 |  |  | = Table 12; annotated deg=2 |
| Fig3b / MBPP slice1 / Fixed S Save | 17.0 |  |  | = Table 12 |
| Fig3b / MBPP slice1 / LW2S Save | 31.2 |  |  | = Table 12 |

### 7.13 In-text numbers
| cell | reported | ours | diff | note |
|---|---|---|---|---|
| §5.3 slice1 LW2S verifier-skip count | 57 | | | = Table 12 n_v |
| §5.4 MBPP 3×50 seeds / skip summarizer / degradations | 0 (pass rate equal to full) | | | calibration seeds |
| §5.4 MBPP 3×50 seeds / skip verifier / net pass-rate change | +3 tasks | | | calibration seeds |
| §5.4 slice0 guarded verifier skip / Acc | 70 (from 69) | | | = Table 14 "both executors pass" |
| §5.4 slice0 guarded verifier skip / Deg | 0 | | | |
| §5.4 slice0 guarded verifier skip / Save | 15.75 | | | single-stage |
| §5.4 slice1 unguarded verifier skip / Acc | 61 (from 63) | | | = fixed skip verifier |
| §5.4 slice1 unguarded verifier skip / Deg | 2 | | | |
| §5.4 slice1 code-guard single-stage / Acc | 63 | | | |
| §5.4 slice1 code-guard single-stage / Save | 12.89 | | | |
| §5.5 slice1 AST equality / selected | 94 of 100 | | | = Table 14 |
| §5.5 slice1 AST equality / Deg | 2 | | | |
| A.6 14B MMLU fixed V / Acc change | 82.0 → 83.0 | | | = Table 7 |
| A.6 14B MMLU consensus / Acc change | 82.0 → 84.0 | | | = Table 7 |
| §4.2 MMLU coverage | 100/100 | | | = Table 11 |
| A.1 Qwen7B tokens per trace (DERIVED) | 1,930 | | | 12.74 M / 6,600 |
| A.1 Mistral tokens per trace (DERIVED) | 2,272 | | | |
| A.1 Qwen14B tokens per trace (DERIVED) | 2,180 | | | |
| A.1 Debate tokens per trace (DERIVED) | 2,617 / 2,553 | | | |

---

## 8. Open questions affecting reproduction
1. **Q1 Training split for the gate.** "fitted on training traces and then scored on calibration traces", but the 1,100-task Qwen ledger leaves no room for a separate training set (1,090 tasks are already accounted for by test and calibration). Is it cross-fitting, the calibration sources themselves, or the 10 leftover tasks? This changes every learned-gate cell. (U7)
2. **Q2 Prompts and decoding.** Absent. They control Full accuracy (e.g. Qwen MATH 65.2) and every Save cell. Without the supplement, Save alignment will be loose.
3. **Q3 Task identities.** MATH 250, "seed55" and the 140 calibration tasks; GSM8K 200 and 50; MMLU 100, "seed2" and rotations; MBPP slice0, slice1 and the 3 calibration seeds; the debate slice. Only `mmlu_test_13860` is pinned down. With n = 100 slices, sampling noise alone is about ±4.6 points of accuracy.
4. **Q4 MBPP version and slicing.** full or sanitized; which split the slices come from; whether slice1 is the same 100 tasks in Table 1, Table 7 (14B) and the debate.
5. **Q5 Mistral version.** v0.1, v0.2 or v0.3. The Full accuracies (MATH 12.8, GSM8K 39.5, MMLU 55.0, MBPP 28/25) are the only anchor.
6. **Q6 Mistral cell arithmetic.** Many Mistral Acc cells are not multiples of 1/n for the n implied by the Table 9 UCB95 values (250/200/300/100), nor averages of three integer-percent rotations. The averaging or merging protocol is unknown (rotations over what? are Save and Deg averaged or summed?).
7. **Q7 "LW2S transfer".** Is the Mistral gate retrained on Mistral traces or transferred from Qwen (gate, τ or both)?
8. **Q8 Baseline implementations.** Which RouteLLM router (SW ranking, matrix factorization, BERT, causal-LLM classifier)? What are GraphPlanner's "memory features"? AutoMix's confidence source and value function? The Prompt-LLM prompt and probability extraction? What threshold objective do the baselines use? The baselines' degradation pattern (each degrades somewhere) depends on these choices.
9. **Q9 Calibration details.** Is the guard applied inside the sweep? What is the tie rule (Table 10's MBPP verifier τ = 1.00 suggests larger τ)? What are the "optional guard steps"? Is "cal. n" in Table 10 the calibration size or the selected count? How do sources with zero selections behave?
10. **Q10 τ = 1.00 with a logistic regression.** If the MBPP verifier gate were a constant predictor (p = 1), slice1 would select all 58 "both executors pass" tasks, but Table 12 reports n_v = 57. Either the probabilities are rounded, or float64 gives p == 1.0 for one excluded task, or the constant-predictor rule does not apply.
11. **Q11 Visible versus scoring tests (MBPP).** Table 14's "verifier passes tests" selects exactly the Full pass counts (69 and 63), which suggests the scoring tests equal the visible tests. Unconfirmed.
12. **Q12 Saving aggregation.** Ratio of sums or mean of per-task ratios. Also, LW2S two-stage savings (28.5 and 31.2) exceed fixed skip verifier (24.2 and 25.1) although 31 and 43 tasks take the cheaper summarizer skip. Check against the V7 oracle bound.
13. **Q13 Hindsight policy (Table 8).** The definition of "Hindsight reward-improving skip" (69.0 / 25.79) is not given (U20).
14. **Q14 Executor diversity.** How do the two executors differ: different seeds, different temperatures, or different prompts? It drives every agreement guard (Tables 7, 8, 14).
15. **Q15 Debate composition.** Why two debate runs (200 and 250 tasks), and how are they split into training, calibration and test?
16. **Q16 Supplement availability.** The OpenReview forum `npXmXMW9D3` may carry the claimed supplement (code, task IDs, traces). It was not readable here (browser verification). If it exists, re-scoring the released traces would align most cells exactly at almost zero GPU cost.
