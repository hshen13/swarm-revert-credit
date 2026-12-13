# Reproduction of similar papers: shared rules (read in full every round)

Workspace: `/workspace/repro_similar`. The main line (Claude) owns the plan, the cards in `cards/`, this file,
`CODEX_GOAL.md`, `DESIGN_v0.md` and `ANSWERS.md`. You (codex) build, run, measure and report.

Goal in one line: reproduce every table, small table, ablation and figure of the papers in `CODEX_GOAL.md`, and
align each reproduced number with the number the paper reports, cell by cell, within one week (deadline
2026-12-09T16:00Z).

## 1. Write scope and processes
1. Write only inside `/workspace/repro_similar`: `code/ ext/ data/ results/ figs/ logs/ queue/ rounds/ venv/
   ALIGN_*.md REPRO_*.md STATE.md QUESTIONS.md`. Never write `cards/`, `papers/`, `COMMON.md`, `CODEX_GOAL.md`,
   `DESIGN_v0.md` or `ANSWERS.md`. Every other workspace (`/workspace/arr_*`, `/workspace/aaai27_*`,
   `/workspace/mllm_repro`, ...) is read-only. Do not modify `/workspace/arr_swarm/code/.venv` or any other
   workspace's environment; build your own environment in `venv/`.
2. Never kill any `codex`, `run_*_loop.sh` or `launch.sh` process, nor any process of another workspace. Stop
   your own jobs by numeric PID only, in a command of its own, after reading the PID with `ps`. Never `pkill`,
   never `pgrep -f`. After stopping a job, check `nvidia-smi --query-compute-apps` and `ps` for orphaned vLLM or
   trainer processes of this workspace and stop them by PID.
3. Launch every GPU job detached: `setsid nohup bash /workspace/arr_sd_shared/launch.sh /workspace/repro_similar
   <name> bash /workspace/arr_shared/gpu_run.sh <cmd...> > /dev/null 2>&1 < /dev/null &`. Launch once, then
   confirm with a separate read-only `ps`/log check; never put a launch inside a retry loop. Each job has a
   `timeout` and is at most 4 h; longer training is a chain of resumable links with checkpoints.
4. GPU: the single A800 80 GB of this machine, through the shared lock `/workspace/arr_shared/gpu_run.sh`. No other
   GPU or machine. This workspace is LOW priority in the lock: it yields to the `arr_swarm` jobs, which must finish
   first. Inside the lock the card is yours. Pack small jobs: several small-model runs (models up to 4B, LoRA or
   full fine-tune of 0.6B/1.7B) may run concurrently inside one locked job when memory allows; record the packing
   in the job log. Every entry point wraps its work in try/except and exits with `os._exit` after reaping
   children, so a crashed vLLM engine cannot hold the lock.
5. Disk: keep at least 40 GB free on `/`. Models live in `HF_HOME=/workspace/.hf_home`. Large models needed only by
   one stage are downloaded right before it and may be deleted after it (only models you downloaded for this
   workspace, listed in `data/DOWNLOADED.md`). Never delete anything else.

## 2. What you may download
- The models and datasets listed in the download sections of the cards for the papers in `CODEX_GOAL.md` (exact
  ids there), into `HF_HOME`. Record each download (id, revision, size, time) in `data/DOWNLOADED.md`.
- pip packages named in the cards (e.g. `pybullet`, `sentence-transformers`, `pyserini`), into `venv/` only.
- Code: the repos already cloned in `code/` (MAS_Gate, AAAI_Wrong-but-Useful) and those named in the cards as
  optional reference code (e.g. `OpenMLRL/CoMLRL`). Clone into `ext/<name>` at a pinned commit; record URL, commit,
  licence, time in `ext/SOURCES.md`.
- Anything else: ask in `QUESTIONS.md` first. Gated models (Llama) work only if the token on this machine already
  has access; if not, write the blocker to `QUESTIONS.md` and continue other work.
- No closed API models. Where a paper used one, run the card's open substitute, mark the row SUB, and never present
  it as aligned.

## 3. Executing model-written code
MBPP-style tasks (COSAC, Learning What to Skip) score generated programs by running unit tests. Run them only
inside a sandbox: a fresh temporary directory, `unshare -n` (no network) or equivalent, CPU and memory rlimits,
a wall-clock timeout (default 10 s per test), no access to the workspace or home directory. Never run generated
code outside this sandbox and never with network.

## 4. Fidelity and honesty
1. Every number you report comes from a file written by a script you ran; keep the script, the raw outputs and the
   exact command. Never type a number by hand, never fill a cell from the paper.
2. Use the paper's exact setting wherever the card says it fits. A cut (fewer seeds, fewer steps, substitute
   model, quantization) is allowed only where the card or `ANSWERS.md` allows it; label every cut cell `CUT:` with
   the reason, in the alignment file and in the reproduced table.
3. Unspecified details: take the card's "most literal choice", record it in `REPRO_<paper>.md` section "Choices",
   and do not tune it to move toward the paper's number. You may run a documented calibration only where the card
   prescribes one (e.g. matching a frozen-model baseline accuracy before training).
4. A failed or mismatched reproduction is a result. Report it with the evidence; do not rerun until it matches.
5. Seeds: record every seed. If the paper's seeds are unknown, use 0..n-1.

## 5. Outputs per paper
- `ALIGN_<paper>.md`: the card's alignment templates with `ours`, `diff` and `note` filled for every cell, plus a
  summary line per table (cells within the card's tolerance / total).
- `REPRO_<paper>.md`: setup actually used, choices, cuts, runtime and GPU-seconds per table, and every reproduced
  table in the paper's own layout (same rows, columns and order), with the paper's value and ours side by side
  (big tables, small tables, ablations).
- `figs/<paper>/`: every figure regenerated from our data in the paper's layout, and a side-by-side panel with the
  paper's values (from the card) where the card gives them.
- `results/<paper>/`: raw outputs, logs, per-seed numbers.

## 6. Questions
Write questions to `QUESTIONS.md` as `## Qn — title`, with your proposed default. Continue with the default unless
the question blocks the work; the main line answers in `ANSWERS.md`, which overrides your choices.
