# Amendment 26 — expected-consequence revert credit, with predictions

Applies to qwen35_9b stage D. Predictions are written before any run. Gold hops label outputs only; they never enter training or the runtime. Training uses the final-answer aliases, as s_sync already does.

## 1. Why

Measured on the saved S-s2 training rollouts of Amendment 25 (updates 1–8, 512 rollouts), with gold hops for labelling only (`/tmp/claude_bridge_credit.py`, `/tmp/claude_chain_break.py`):

- **Whole rollouts carry no credit.** 274 of 512 rollouts (0.535) end with no final-answer alias on the board. In every one of them every reader output and the final answerer get credit exactly 0, because s_sync is 0 on the final board and on every reverted board.
- **Bridge cards.** Of 378 posted bridge cards (the exact span of a non-final hop, from that hop's paragraph), 208 (0.55) get exactly 0. The other 170 get mean +0.29. Final-hop exact cards get mean +0.74 (235 cards).
- **Where the chain breaks.** Of the 274 zero-credit rollouts:
  - 193: the last-hop holder had been woken and did not post the answer;
  - 18: a bridge was posted but the last-hop holder was not woken;
  - 63: no bridge was posted.
- **What the woken last-hop holders wrote** in those 193 rollouts (195 calls, router check): duplicate_value 83, text longer than 60 characters 48, sentence_not_located 22, another value posted 27, value_equals_key 10, format 3, NONE 2.

Revert credit gives a card one sample of its consequence. The sample is unbiased, but a card upstream of a link that failed in this sample gets 0. Its expected credit is therefore multiplied by the success rate of every later link, and the first link of the relay learns only as fast as the last one succeeds.

## 2. Rule (arm S-EC)

S-EC changes one thing in S. Each reader output's credit is the expectation of its revert credit over the outputs of the answer-capable woken readers, computed by teacher forcing instead of taken from the one recorded sample.

- **Answer-capable woken reader.** A reader call r in wave ≥ 2 (woken by the router) for which `check_card` would accept `VALUE: α`, for some final-answer alias α, against r's evidence and the board r saw. 𝒜_r is the set of such α. This uses only the runtime's acceptance rule and the final-answer aliases.
- **Probability.** p_r(α) is the probability that r emits `VALUE: α` followed by its end-of-turn token. It is computed by teacher forcing on r's recorded prompt (`prompt_ids`) with the adapter that generated the rollout, at the rollout sampling distribution (temperature 0.7), with no gradient. If the rollout sampler truncates (top-p/top-k), use temperature 0.7 without truncation and state this in the report.
  - p_r = Σ_{α∈𝒜_r} p_r(α).
  - α_r is the α with the largest p_r(α).
  - r's hypothetical card is the card `check_card` returns for `VALUE: α_r`.
- **W.** W is the set of answer-capable woken readers of the rollout. If |W| > 3, keep the 3 with the largest p_r; the others keep their recorded outputs.
- **Credit.** For a reader output m whose reader is not in W, take V = W; if its reader is in W, take V = W ∖ {m's reader}. For each S ⊆ V:
  - B_S is the final board with C(r) removed for every r ∈ V, after which each r ∈ S posts its hypothetical card. A hypothetical card wakes no one.
  - The weight is w_S = Π_{r∈S} p_r · Π_{r∈V∖S} (1 − p_r).
  - A_m^EC = Σ_S w_S · [s_sync(B_S) − s_sync(B_S ∖ C(m))], where C(m) comes from the recorded wake records. A hypothetical card of an r ∈ C(m) is removed with the cone.
- **Unchanged parts.**
  - An output that posted nothing keeps A = 0.
  - The final answerer keeps S's credit, 1[â ∈ 𝒜(B)] − s_sync(B), on the recorded board.
  - When W is empty, A_m^EC equals S's A_m.
- **Why it is the right expectation.** Under closed reads, and if an output of r other than an alias card adds nothing to s_sync, A_m^EC is the expectation of S's credit A_m over the outputs of V given everything else in the rollout. It has the same mean as A_m and no larger variance (Rao–Blackwell). Under it, a bridge whose woken holder failed is credited with p_r times the value of the board on which that holder had posted the answer, instead of 0.
- **Cost.** One prefill per (r, α), and at most 2^|V| board rescorings per posted card, where S needs one.

Everything else follows S exactly:

- the Amendment 22 schedule and S's seeds (not S-s2's);
- 8 updates × 8 optimizer steps;
- the same loss and the same answerer treatment as S;
- a 5 GPU-hour cap.

## 3. Experiments

Run E5a first. E5b waits for the training-prediction file described below.

### E5a · Credit on saved rollouts, inference only

- **Inputs.** The S-s2 training rollouts of Amendment 25 E4, updates 1–8. Rollouts of update k use the adapter after update k−1; update 1 uses a′.
- **Compute.** A^EC for every reader output, next to the recorded A. Do not train.
- **Report.**
  - (i) Share of rollouts in which every reader output has |credit| < 1e-3, under A and under A^EC.
  - (ii) Bridge-exact cards (gold-labelled, as in §1) with |credit| < 1e-3, under A and under A^EC.
  - (iii) Over all answer-capable woken readers: the mean p_r, and the share whose recorded output was an α card. Also give the mean p_r separately for readers whose recorded output was and was not an α card.
  - (iv) Mean A and mean A^EC over bridge-exact cards, final-hop exact cards, other posted cards, and the final answerer.
  - (v) The distribution of |W|, and how often the cap of 3 binds.
  - (vi) GPU seconds.

### E5b · Training, arm S-EC

- **Evaluation.** Evaluate at u4 and u8 on the 50 development questions and on H300, full and wave-1-only, in the A25 E4 format, including the woken-holder classes and completion tokens.
- **Logging.** Save, for each output, the recorded A, A^EC, p_r and |W|.
- **Training predictions.** These are sealed in `amend/A26_TRAINING_PREDICTIONS.md`, written after E5a is reported. Do not start E5b until that file has a `.sha256` and a `.REGISTERED_AT`.

## 4. Predictions for E5a (judgment)

| Id | Prediction | Basis |
|---|---|---|
| Y1 | Share of zero-credit rollouts: 0.535 under A (recomputed; must match within 0.01) and ≤ 0.30 under A^EC (point 0.22) | 193 of 274 zero rollouts have a woken last-hop holder |
| Y2 | Bridge-exact cards with |A^EC| < 1e-3: ≤ 0.20 (0.55 under A) | As Y1 |
| Y3 | Calibration: over all answer-capable woken readers, \|mean p_r − share of recorded α cards\| ≤ 0.05 | p_r is the sampling distribution |
| Y4 | Over bridge-exact cards, mean A^EC is within 0.05 of mean A | Same expectation (§2) |
| Y5 | Mean p_r over answer-capable woken readers whose recorded output was not an α card: 0.02–0.30 (point 0.10) | Most of these readers repeated the bridge value |

## 5. Report

- **TRAIN_A13_REPORT.md.** Add an "Amendment 26" section with the E5a table, Y1–Y5 marked passed or failed, and later the E5b rows in the A25 E4 format.
- **STATE.** Record "Amendment 26 <part> recorded" after each part.

## 6. Unchanged

- **Hard rules.** Gold hops never enter training or the runtime.
- **A49.** The Stage 2B hold stays.
- **Shared GPU.** `/workspace/repro_similar` (deadline 2026-12-09T16Z) may take the lock between parts.
- **Process.**
  - Do not stop a running job.
  - If a part conflicts with an existing card, write a question in QUESTIONS.md and continue with the other parts.
