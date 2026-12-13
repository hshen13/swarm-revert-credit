# Swarm-RL: shared rules (read in full every round)

Workspace: `/workspace/arr_swarm`. One paper with code. The main line (Claude) owns direction, plans, locks,
`lit/` and `paper/`; you (codex) build, run and report.

## 1. Rules taken over from the SD4 projects

Read `/workspace/arr_sd_driver/COMMON.md` sections 1, 3, 4, 4a, 5a and 7 every round. They apply here word for
word, with the changes below. Sections 2, 5 and 6 of that file do not apply.

Changes:
1. **Write scope.** Only inside `/workspace/arr_swarm`: `code/ data/ ext/ results/ logs/ queue/ plan/ rounds/
   adapters/ STATE.md QUESTIONS.md SMOKE_REPORT.md PILOT_REPORT.md REPORT.md`. Never write `paper/`, `prereg/`,
   `amend/`, `lit/`, `DESIGN_v0.md`, `COMMON.md`, `CODEX_GOAL.md` or `ANSWERS.md`. Every other workspace and
   `/workspace/arr_sd_shared/` are read-only; a problem with the shared tools goes to `QUESTIONS.md`.
2. **Processes.** Never kill any `codex`, `run_*_loop.sh` or `launch.sh` process, nor any process of another
   workspace. Stop your own jobs by numeric PID only, in a command of its own, after reading the PID with `ps`.
   Never `pkill`, never `pgrep -f`. After stopping a job, check `nvidia-smi --query-compute-apps` and `ps` for
   orphaned vLLM or trainer processes of this workspace and stop them by PID; end jobs by process group.
3. **GPU.** This card is ours alone; use no other GPU or machine. Same ticket queue and lock
   (`/workspace/arr_shared/gpu_run.sh` inside a detached `/workspace/arr_sd_shared/launch.sh` job; models through
   `fetch_then_run.sh`). The SD4 workspaces still queue jobs; the queue is first come, first served. One ticket
   of this workspace waiting at a time, each job at most 2 h, each with a `timeout`, each a chain link that
   queues the next prepared job when it ends. Inside the lock the whole card is yours: vLLM
   `gpu_memory_utilization` up to 0.92, training up to 76 GB. Every entry point wraps its work in try/except and
   exits with `os._exit` after reaping children, so a crashed vLLM engine cannot hold the lock.
4. **Serving.** Requests of one round are sent concurrently and at once. `max_num_seqs` and client concurrency at
   least 64 for models up to 12B and at least 32 for the 26B to 31B models, `max_num_batched_tokens` 16384, no
   `enforce_eager`. Never one request at a time except in configuration E0, which measures exactly that.
5. **Disk.** Floor 40 GB. The 26B, 27B and 31B models are on disk one at a time; order the work model by model.
   A single non-model download above 2 GB needs an entry in `QUESTIONS.md` with its size first.
6. **No API models.** Every agent, judge and baseline uses a local model on this GPU.
7. **No model-written code is executed** in any arm. Math answers are compared as strings or numbers by our own
   scorer.
8. **Deadlines.** The SD4 date of 2026-12-01 does not apply here.

## 2. Third-party code and data

- Clone only what `CODEX_GOAL.md` names; anything else goes to `QUESTIONS.md` first. Clone into `ext/<name>` at a
  pinned commit; record URL, commit, licence and retrieval time in `ext/SOURCES.md`.
- Read a repository's entry points before running any of its code. No `sudo`, no system packages. Extra Python
  packages go into a venv inside the workspace, with versions listed in `code/ENV.md`.
- Our own code lives in `code/` and contains no copied third-party source.
- Datasets: public, not gated, licence recorded, revision and sha256 recorded. Anything behind a login stops that
  item and goes to `QUESTIONS.md`.

## 3. Measurement rules (every experiment)

- **Truthful.** The targets in `CODEX_GOAL.md` are the user's targets. The result is whatever is measured. A
  method that does not beat a baseline is reported as such. Never change a task, a prompt, a split, a decoding
  setting or a scorer to move a number.
- **Fair.** Every arm uses the same base weights, the same LoRA shape, the same optimizer settings, the same
  training problems and the same test problems. Hyper-parameters are chosen once with a baseline arm, never with
  OURS. A baseline runs the structure and the reward rule of its own paper; where official code exists, the reward
  function is checked against it and the check is saved.
- **Budgets are logged, not assumed.** For every episode, judge call, counterfactual continuation and training
  step: prompt tokens, cached prompt tokens, completion tokens, wall-clock seconds, and GPU seconds inside the
  lock. Judge calls and continuations count toward the cost of the arm that uses them.
- **Speed.** End-to-end token speed = completion tokens divided by wall-clock seconds from the first request of
  the workload to the last response, with prefill, judge calls and continuations inside the interval. Model load
  time is excluded and reported separately. Every speed number is the median of three repeats on the same
  workload with the spread shown, taken while this workspace holds the GPU lock.
- **A score that can move.** A cell (base, task) enters training only if the seed score of the base on the
  development items lies between 0.20 and 0.80. The completion cap is chosen so that fewer than 5% of seed
  responses are cut; the share that is cut is reported in every run. Answers that cannot be parsed count as wrong
  and their share is reported.
- **Sampling.** Distinct samples use distinct seeds. Before any vote or group statistic, count the distinct
  outputs per problem and report it. A flat vote curve is a defect to investigate.
- **Trivial references next to every headline number.** Single-agent vote at equal completion tokens next to
  every swarm result; reward by post length next to every rubric.
- **Splits.** Training pool, development set and test set are fixed by seed before any run. Prompts, rubric
  wording and thresholds are developed on development items only. Test items are scored once per locked run.
- **Reference solutions** may be shown to a judge during training. They are never shown to an agent and never used
  at test time; assert both in code.
- **Intervals.** Cluster bootstrap over problems, 10,000 resamples, paired differences between arms on the same
  problems, one resampling plan shared by all arms.
- **Gemma-4.** Forward passes outside vLLM whose logits or gradients are used (training, log-probabilities) run
  with eager attention. BF16 with SDPA gave wrong values for this family (`/workspace/arr_laserread`, answers
  A15 and A16).
- **CPU preflight before the GPU** for every base: tokenizer, chat template, thinking switch off, exact load
  arguments, LoRA wrapping, one forward and one backward pass on a short sequence.

## 4. Reporting

As SD4 section 7, plus `results/report_data.json`: every number of a report as a machine-readable cell with the
script and input hashes that produced it. Stage markers on the last line of `STATE.md`: `WAITING_GPU`,
`WAITING_APPROVAL`. The driver stops only on the file `queue/DRIVER_STOP`, which the main line creates; never
create it. Before any stop, make sure a GPU job that needs no decision is queued if one exists; an idle GPU with
work waiting on a question is the failure to avoid.

`QUESTIONS.md` holds only entries that need a decision of the main line, each starting with `## Q<nn>` and ending
with the decision asked for. Pick the option you would take, state it, and continue with work that does not
depend on the answer.

**Keep the rounds cheap.** Codex usage is limited per time window and shared with the SD4 loops. A round that
only waits writes at most three lines to `STATE.md` and no status files. Append at most ten lines to `STATE.md`
per round. Read the last 120 lines of `STATE.md`, not the whole file. Do not reread `lit/` unless a task needs a
specific fact. Rebuild a report only when a result changed.

**Scope of the code.** Build what `CODEX_GOAL.md` lists. Handling of rare failures is added only after a real run
failed on that exact case. No audit scripts, checksum files or validation layers beyond what a rule above asks
for.
