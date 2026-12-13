# Goal: reproduce five similar papers, every table and figure aligned, within one week

Deadline 2026-12-09T16:00Z. One A800 80 GB, shared with the `arr_swarm` queue, which runs first (about 20 h from
2026-12-02T16Z). The GPU budget for this workspace is therefore about 145 GPU-hours of wall-clock. Use packing
(COMMON 1.4) to fit.

Papers, cards and sources (cards are the specification; read the card of a paper before working on it):

| Paper | arXiv | Card | Source in `papers/` | Code | Plan |
|---|---|---|---|---|---|
| LW2S: Learning What to Skip | 2609.30734v1 | `cards/lw2s.md` | `src_2609.30734v1/` | none (reimplement) | full |
| COSAC | 2604.17693v3 | `cards/cosac.md` | `src_2604.17693v3/` | none (reimplement; MA-GRPO ref code OpenMLRL/CoMLRL) | full, paper settings |
| Ben-Gal & Tong, Marginal-Contribution Policy Gradients | 2604.22785v3 | `cards/bengal_tong.md` | `src_2604.22785v3/` | none (reimplement) | full |
| MAS-Gate | 2610.17613v2 | `cards/mas_gate.md` | `src_2610.17613v2/` | `code/MAS_Gate` | attribution part: Table 3, Table 7, Figure 2 exactly; other tables not run this week |
| Wrong but Useful | 2608.14375v2 | `cards/wrong_but_useful.md` | `src_2608.14375v2/` | `code/AAAI_Wrong-but-Useful`, data `data/wrong_but_useful` | CPU rebuild from released data first; GPU replays only if time remains |

Use the LaTeX sources in `papers/` as the authority for every reported number (the cards transcribed them; if a card
and the source disagree, the source wins and you note it).

Models and datasets already downloaded or downloading by the main line into `HF_HOME` (see
`data/fetch_week1.log`): Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct, Mistral-7B-Instruct-v0.3,
all-MiniLM-L6-v2, gsm8k, mbpp, SVAMP, mmlu, hendrycks_math, and Llama-3.2-3B-Instruct if the token has access.
Qwen3-0.6B, Qwen3-1.7B, Qwen3.5-4B, gemma-4-31B-it are already cached.

## Stages (in this order; CPU stages may run while the GPU is busy with arr_swarm)

**S0. Environment (CPU).** Build `venv/` (Python 3.10+, torch with CUDA, vllm, transformers, peft, trl or your own
PPO/GRPO loop, scikit-learn, scipy, sentence-transformers, pybullet). Smoke-test vLLM on Qwen3-0.6B inside one short
locked GPU job. Write `STATE.md` lines as you go.

**S1. CPU-only tables (no GPU).**
- Wrong but Useful: everything its card marks as rebuildable from released data on CPU (Level-1 figures/tables,
  card step A2 for Table 6 S−C margins, Table 2, Table 7 rows, Table 3 observed label counts, Holm/BY arithmetic of
  Table 12, Figure 2B if A2 works). Fill `ALIGN_wrong_but_useful.md` for those cells.
- Ben-Gal & Tong: the toy system (Table 6, Table 7, Figure 2, T0 example, T1 unit tests) per its card.
- COSAC: the robotics runs (PyBullet, CPU) per its card.
- LW2S: descriptive tables that need no model (card says 0 h) and the derived cells.

**S2. Implementations and tests (CPU).** Implement LW2S (workflows, skip intervention, re-run labels, gates,
baselines approximations as specified), COSAC (credit, ridge, bins, MA-GRPO and other baselines as the card says),
and Ben-Gal & Tong (router, signals, estimators, updates) with the unit tests the cards list. Each implementation
must pass its card's validation checks on CPU before any GPU run.

**S3. GPU, after arr_swarm finishes, cheapest first:**
1. LW2S: all traces and tables (card: about 6-12 GPU-h). Model by model.
2. COSAC: bandit and XOR, ARC, MBPP (card: about 60 GPU-h at paper settings; pack seeds concurrently).
3. Ben-Gal & Tong: frozen-agent calibration first (card: match accuracies within ±0.02 before training), then the
   studies in the card's order (card: about 105 GPU-h serial; pack 2-3 runs concurrently).
4. MAS-Gate attribution: Table 3, Table 7, Figure 2 (card: about 13 GPU-h). Download the localizer models one at a
   time right before use and delete each after its runs (COMMON 1.5). Llama-3.1-8B only if the token has access;
   otherwise mark that row as not run.
5. Wrong but Useful GPU replays, only with time left before the deadline, in the card's order.

If by 2026-12-07T00:00Z the projected finish of S3 items 1-4 is after the deadline, use the cuts each card names
(e.g. fewer seeds), label them, and write the projection and the chosen cuts to `STATE.md`.

**S4. Reports.** For every paper: `ALIGN_<paper>.md`, `REPRO_<paper>.md`, `figs/<paper>/` as in COMMON 5. Finally
`REPORT.md`: one table per paper with cells aligned / total / out of tolerance, the cuts, the GPU-hours used, and
the three largest mismatches with their likely cause.

## Status lines
End every round with at most ten progress lines in `STATE.md`. When only waiting for the GPU is left, end
`STATE.md` with the line `WAITING_GPU`.
