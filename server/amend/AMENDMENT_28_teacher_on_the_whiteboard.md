# Amendment 28 — Teacher on the whiteboard: on-policy distillation of the model's own long thinking into the swarm, with predictions

Applies to qwen35_9b stage D on MuSiQue. Written before any run. Gold hops label outputs only; they never enter training, the teacher or the runtime. The final-answer aliases are used in training only, as s_sync already uses them. The runtime at test time is unchanged.

## 1. Why

- **The gap.** On the first 100 H300 questions, long thinking (the same model, thinking on, all evidence) scores 0.630 EM at a mean of 52.9 s per question (blocks of ten, A25 E1). S u8 scores 0.413 on H300 at 1.356 s; on the paired 100 the gap is −0.210 [−0.320, −0.100].
- **Where S loses** (A25 E4 and A26 E5a, S-s2 training rollouts):
  - 274 of 512 rollouts carry zero reader credit. In 193 of them the woken last-hop holder did not post the answer.
  - Over the 294 answer-capable woken readers, the rollout adapter gives the answer card a mean probability p_r = 0.140. For the 249 that did not post it, p_r = 0.043.
  - Taking the expectation over those readers (E5a) cut the zero-credit share only from 0.555 to 0.402, because p_r is small.
  - On H300, S has a final-answer alias on the final board in 0.573 of questions but answers 0.413 correctly.
- **Diagnosis.** Every signal S trains on comes from outputs the swarm itself samples. A card the swarm almost never samples cannot be credited by any credit rule. A teacher that already knows the right card can score every output the swarm does sample, including the wrong ones.

## 2. Method (arm S-TW)

### 2.1 Teacher

- **Note.** For each training task x, draw one long-thinking sample from the base model with the request of the long-thinking reference (`reference_request(..., "long_thinking", ...)`: thinking on, all evidence, cap 8192, its seed rule). The note c(x) is the full completion text, thinking included, through the final answer line.
- **Kept notes.** Keep c(x) only if the completion ended before the cap and its parsed answer matches a gold alias. A task without a kept note gets no teacher term.
- **Teacher policy.** π_T(y | s, c) is the frozen starting adapter a′ given the seat prompt s, with the note inserted at the start of the seat's user turn:
  `Notes from a solver who read every document:\n<c>\nEnd of notes.\n\n` followed by the original user turn. Nothing else in the seat changes.

### 2.2 Objective and update

A rollout τ is the sequence of calls (s_m, y_m). The runtime builds each seat s_m from earlier outputs. Let P_θ(τ) = Π_m π_θ(y_m | s_m), and let P_T(τ) = Π_m π_T(y_m | s_m, c) on the same seats. S-TW maximizes

  J(θ) = E_{τ∼P_θ}[R(τ)] − β · KL(P_θ ‖ P_T).

By the chain rule, KL(P_θ ‖ P_T) = E_τ Σ_m Σ_t [log π_θ(y_{m,t} | ·) − log π_T(y_{m,t} | ·)]. The per-token weight in S's loss becomes

  Â_{m,t} = A_m + β · ρ_{m,t},  ρ_{m,t} = log π_T(y_{m,t} | s_m, c, y_{m,<t}) − log π_old(y_{m,t} | s_m, y_{m,<t}).

- **A_m** is S's credit, unchanged: revert credit for reader outputs and S's coefficient for the final answerer.
- **β = 1.** One nat of divergence trades against one unit of reward, and R ∈ [0, 1]. The KL-regularized optimum is P* ∝ P_T · exp(R / β), the teacher tilted toward the reward.
- **Discount 0 on the divergence term.** Each token gets its own log ratio, not the sum over later tokens and later calls. This is the usual on-policy distillation choice. The downstream effect of an output is carried by A_m through its cone. The dropped sum is the only difference from the exact gradient of J.

### 2.3 Which calls get the teacher term

- Every reader call, whether it posted, wrote NONE or was rejected, on a task with a kept note.
- An answerer call only if its board holds a final-answer alias. On a board without one, the teacher would answer from the note, which the seat cannot support.
- All other calls: ρ = 0.

### 2.4 Computation

- ρ uses teacher-forced prompt log-probabilities from the vLLM scoring path at temperature 1 with no truncation. The teacher side is a′ with the note. The π_old side is the rollout adapter on the recorded prompt. Both sides use the same engine.
- S's PPO ratio, clipping and loss are unchanged; only the per-token weight changes from A_m to A_m + βρ_{m,t}.
- **Test time.** No teacher and no note. The runtime and its caps are S's.

### 2.5 Everything else follows S

- The Amendment 22 schedule and S's seeds; starting adapter a′.
- 8 updates × 8 optimizer steps; S's loss, learning rate and answerer treatment.
- Caps: 1 GPU-hour for the notes; 6 GPU-hours for S-TW training and evaluation, including teacher scoring.

**Regression check (CPU).** With β = 0, S-TW's per-token weights and loss on a saved S update equal S's exactly.

## 3. Control arm BL-1TW

This arm answers whether a swarm is needed once the teacher exists: the same teacher term on the one-agent runtime.

- Everything as BL-1GRPO in Amendment 24: one agent, the no-thinking reference request, the same tasks, updates, group size, optimizer steps and starting policy.
- Per-token weight: BL-1GRPO's group-centred outcome plus βρ_t, with β = 1 and discount 0. The teacher is BL-1GRPO's starting policy, frozen, with the same note inserted in its user turn. Every call on a task with a kept note gets the term.
- Cap 3 GPU-hours.

## 4. Experiments

Run in order. Each part records "Amendment 28 <part> recorded" in STATE.

### T0 · Notes and teacher check, inference only

- **Notes.** Generate the notes for the 128 tasks on S's schedule. Report the kept share, the cut share, completion tokens (mean, median) and GPU seconds.
- **Teacher in the seat.** Use the saved S-s2 rollouts of A25 E4, the same inputs as E5a.
  - For every answer-capable woken reader (E5a's definition) on a task with a kept note, compute p_T: the E5a quantity p_r, but with the teacher (a′ plus the note) in place of the rollout adapter. Exact `VALUE:` sequence plus end-of-turn token.
  - Compute p_T and p_r both at temperature 1 on the same readers. E5a's p_r was computed at the rollout temperature 0.7; list it for reference.
  - Report mean p_T next to mean p_r, paired, for all readers and split by recorded alias or other output.
  - Report the mean per-call Σ_t ρ_{m,t} by class: final-hop exact card, bridge-exact card, duplicate value, text longer than 60 characters, NONE from an answer-capable woken reader, and answerer with an alias on the board. Gold hops are used only to assign these labels.
- **Gate.** If mean p_T exceeds mean p_r by less than 0.10 on these readers, stop before T1 and report. The method needs a teacher that knows better in the seat.

### T1 · Training, arm S-TW

- Evaluate u4 and u8 on dev50 and on H300, full and wave-1-only, in the A25 E4 format, with the woken-holder classes and completion tokens.
- Log, for each output: A_m, Σ_t ρ_{m,t}, and whether the teacher term applied. Per update, log the mean ρ and the share of calls with the term.

### T2 · Training, arm BL-1TW

- Evaluate u8 on dev50 and H300.

### T3 · Held-out comparison

- Evaluate S-TW u8 and BL-1TW u8 on H300 with the A25 E1 protocol: fresh engines, blocks of ten, the fixed probe.
- Report one table with S u8, S-TW u8, BL-1GRPO u8, BL-1TW u8, direct, default thinking and long thinking (its first 100), using the recorded A25 E1 rows for the arms already measured. Columns: EM, F1, mean task seconds, probe-normalized time, and S-TW minus row EM with a paired 95% CI (long thinking on its 100). The CI procedure is A25 E1's.

## 5. Predictions (judgment, written before any run)

| Id | Prediction | Basis |
|---|---|---|
| Z1 | Kept notes: 0.55–0.72 of the 128 training tasks (point 0.63) | Long thinking scored 0.630 EM with a 0.080 cut share on the first 100 of H300 |
| Z2 | Mean p_T ≥ 0.45 over answer-capable woken readers on tasks with a kept note; ≥ 0.35 over those whose recorded output was not the alias. E5a's p_r at temperature 0.7 was 0.140 and 0.043 | The note names the value that the holder's share supports |
| Z3 | Mean per-call Σρ: > 0 for final-hop exact cards; < 0 for duplicate values, text longer than 60 characters, and NONE from answer-capable woken readers | As Z2 |
| Z4 | S-TW u8 on H300: EM 0.43–0.53 (point 0.47); S-TW minus S between +0.02 and +0.12 (point +0.06) | Z2 applied to the 193 failed holders, discounted for 8 updates on 128 tasks |
| Z5 | S-TW u8 mean task time on H300 ≤ 1.6 s (S: 1.356 s) | The runtime is unchanged; more posted cards add little |
| Z6 | S-TW u8 on H300: final-board alias share ≥ 0.62 (S: 0.573); that share minus EM ≤ 0.12 (S: 0.160) | The holder and the licensed answerer both get the teacher term |
| Z7 | BL-1TW u8 on H300: EM 0.32–0.40 (point 0.36); S-TW minus BL-1TW ≥ +0.07 (point +0.11) | One agent without thinking cannot chain hops; BL-1GRPO u8 scored 0.343 |
| Z8 | S-TW u8 stays below long thinking on its 100 questions: gap between −0.20 and −0.08 (point −0.15) | Eight updates on 128 tasks |

## 6. Order and relation to other amendments

- **GPU.** `/workspace/repro_similar` keeps priority until 2026-12-09T16Z. Then T0, T1, T2, T3, then the Amendment 27 fit smokes.
- **Amendment 26.** E5b stays unregistered and is not run unless a later answer registers its training predictions.
- **Amendment 27.** The main line decides which rule is "ours" after T3, and registers `amend/A27_GRID_PREDICTIONS.md` then.
- **CPU now.** Build the note request, the note insertion, the teacher scorer (reusing the E5a p_r path), per-token weights in the S loss, and the BL-1TW arm. Pass the β = 0 regression check and CPU fixtures before any GPU part.

## 7. Report

- **TRAIN_A13_REPORT.md.** Add an "Amendment 28" section: the T0 tables, the gate decision, the T1 and T2 rows in the A25 E4 format, the T3 table, and Z1–Z8 marked passed or failed.
- **Unchanged.** Hard rules; A49's Stage 2B hold; do not stop a running job; if a part conflicts with an existing card, write a question in QUESTIONS.md and continue with the other parts.
