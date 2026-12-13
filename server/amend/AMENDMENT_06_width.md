# Amendment 06: width measurements (measurement only)

Registered before any of these numbers exist. No registered arm, structure, prompt, cap or selection rule changes. OURS stays on hold (A11). Background: DERIVATION_v6 propositions 22 and 23 (copy of the document will be placed next to DERIVATION_v5.md).

## 1. Decode time against width (GPU)

Purpose: test the step-time line t_step = (W + b*kappa*L)/B and the ratio S(b) = b*(W + kappa*L)/(W + b*kappa*L) against measurement, per base.

- Bases: qwen35_9b and gemma4_12b now. Each large base when it is first loaded for smoke part 2.
- One shared prefix of L tokens, L in {2000, 8000}, built from real T1 and T2 prompts cut or concatenated to that length. b sequences sample from that same prefix, b in {1, 2, 4, 8, 16, 32, 64}. Each sequence generates exactly 256 tokens (minimum and maximum both 256), registered sampling temperature, three repeats per cell with different seeds.
- Engine settings: plain batching (E1) and the shared-prefix setting (E4).
- Record per cell: wall time from the first generated token to the last (prefill excluded), tokens per second, seconds per decode step, prefill seconds, peak memory. If a cell does not fit in memory, record the largest b that fits at that L.
- Report: least-squares fit of seconds per step on b*L with intercept, per base and engine setting, with intervals from the repeats; the fitted W/(kappa*L) at each L; measured S(b) next to the fitted line; the smallest b whose measured S(b) reaches 10, or "not reached".
- Cap: 0.5 GPU-h for the two small bases together; 0.3 GPU-h per large base, counted inside smoke part 2.

## 2. Success against the number of samples (CPU only)

Purpose: the elasticity of success with respect to width, d ln J / d ln N, from samples that are already saved.

- Data: saved independent samples per problem (the vote samples of I1 and I1-tok on T1; on T2 any row that saved at least 16 independent answers per problem). If a task has no such row, write "not available" for it; do not generate new samples for this item.
- For k in {1, 2, 4, 8, 16, 32, 64}, as far as the saved samples allow, draw k samples without replacement 1000 times per problem and compute: any-correct@k (at least one of the k is correct) and vote@k (registered vote rule, registered tie rule).
- Report: both curves with task-bootstrap 95% intervals; the elasticity between adjacent k for both; the share of problems with no correct answer among all saved samples.

## 3. Output and schedule

`WIDTH_REPORT.md`, with the tables above and the raw cell files under results/width/. Item 2 runs now on CPU. Item 1 takes the first GPU slot after the running pilot row finishes and before the 05a/05a2 measurement. It must not interrupt a running job. No WAITING_APPROVAL.
