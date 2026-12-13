# FastCodeGeass (FCG): shared rules (read in full every round)

Workspace: `/workspace/arr_fcg`. One ARR-style paper with code. The main line (Claude) owns direction, plans, locks,
`lit/` and `paper/`; you (codex) build, reproduce, run and report.

## 1. Rules taken over from the SD4 projects

Read `/workspace/arr_sd_driver/COMMON.md` sections 1, 3, 4, 4a, 5a and 7 every round. They apply here word for
word, with the changes below. Sections 2, 5 and 6 of that file do not apply.

Changes:
1. **Write scope.** Only inside `/workspace/arr_fcg`: `code/ data/ ext/ sandbox/ results/ logs/ queue/ plan/ rounds/ STATE.md
   QUESTIONS.md PROGRESS_CODEX.md REPORT.md`. Never write `paper/`, `prereg/`, `amend/`, `lit/` or `ext_incoming/` (files the main line hands you). Every other
   workspace and `/workspace/arr_sd_shared/` are read-only; a problem with the shared tools goes to `QUESTIONS.md`.
2. **Processes.** Never kill any `codex`, `run_sd4_loop.sh`, `run_sd4_confirm_loop.sh` or `launch.sh` process, nor
   any process of the four SD4 workspaces. They share this GPU and have registered runs in progress.
3. **GPU.** Same ticket queue and lock (`/workspace/arr_shared/gpu_run.sh` inside a detached
   `/workspace/arr_sd_shared/launch.sh` job; models through `fetch_then_run.sh`). One FCG ticket waiting at a
   time, each job at most 2 h, each with a `timeout`. One job may run several models back to back inside its
   lock hold, and a detached chain may queue the next prepared job when the previous one ends, as the SD4 chains
   do. Requests are sent concurrently in every job (`max_num_seqs` at least 32 for models up to 9B, at least 16
   for the 27B to 30B models, prefix caching on); one request at a time is an SD4 setting for latency and is not
   used here. Phase 1 budget: 30 GPU-h measured inside the lock.
4. **Deadlines.** The SD4 date of 2026-12-01 does not apply to FCG.
5. **Disk.** Floor 40 GB. A single download above 2 GB needs an entry in `QUESTIONS.md` with its size first, except
   model weights fetched through the model manager.
6. **No API models.** Every predictor and every self-improvement run uses a local model on this GPU. Predictions
   of API models that a published dataset contains are data and may be analysed.

## 2. Third-party code and data

- Clone only what `CODEX_GOAL.md` names; anything else goes to `QUESTIONS.md` first. Clone into `ext/<name>` at a
  pinned commit; record URL, commit, licence and retrieval time in `ext/SOURCES.md`.
- Read a repository's entry points before running any of its code. No `sudo`, no system packages, no install
  scripts that write outside the workspace. Extra Python packages go into a venv inside the workspace (a copy of
  `/workspace/arr_sd_shared/venv_sd4`), with versions listed in `code/ENV.md`.
- Our own code lives in `code/` and contains no copied third-party source. Code under CC BY-NC-SA (HyperAgents and
  its derivatives) is used for research runs only and never enters `code/`.
- Kaggle data, gated models and anything behind a login: stop that item and write it to `QUESTIONS.md`.

## 3. Running code that a model wrote

Self-improvement methods execute code and prompts written by the models. This server has no Docker, Podman or
user namespaces, you run as root next to other projects' data, and other projects serve models on local ports
while they take registered timing measurements. Therefore model-written code runs only inside a runner with all
of these properties, each one shown by a CPU test that tries to break it:

1. **Not root.** `setpriv --reuid nobody --regid nogroup --clear-groups`, `no_new_privs` set.
2. **Files.** Landlock (this kernel offers ABI 1; checked 2026-11-19) confines the process: write access to its own
   fresh directory under `/workspace/arr_fcg/sandbox/` only; read access to that directory, to the task data copied
   into it, and to the interpreter and libraries it needs, read-only. No other workspace, no `/root`, no model cache.
3. **Network.** No socket of family INET, INET6, NETLINK or PACKET can be created (seccomp filter). The process
   reaches the one local model endpoint of the run only through a broker that you run outside it (a UNIX socket
   or pipes) and that forwards chat requests to that endpoint and nothing else.
4. **Resources.** `timeout`, and `prlimit` on CPU seconds, address space, file size and process count. No GPU.
5. **Environment.** Stripped of every token, key and `HF_*` variable.

A candidate that breaks a limit fails and is logged; the run continues. If property 2 or 3 cannot be built and
tested here, no method that executes model-written code runs on this server: write it to `QUESTIONS.md` and use
methods whose modification is text that our own fixed program reads (prompt, playbook).

Outside your own GPU lock, use at most 8 CPU worker processes: other projects time their runs on this machine.

## 4. Measurement rules (every experiment)

- **Truthful, as in SD4 rule 1.** A method that does not improve a small model is reported as such.
- **Accuracy alone is never a headline number.** Most candidates do not improve the score, so a predictor that
  always answers "no gain" is accurate and useless. Every table of predictor quality therefore shows, with
  bootstrap intervals over modifications:
  - the base rate of improvement and the confusion matrix at the operating threshold;
  - precision and recall on the class "improves", balanced accuracy, and AUROC;
  - the same numbers for the trivial predictors: always "no gain", always "gain", and a rule that uses the parent
    score alone;
  - what the reproduced papers report (pairwise accuracy on same-parent pairs, Spearman correlation, R^2, error on
    the size of the change), so that our numbers can be set next to theirs.
  Headline numbers are those on which a trivial predictor scores 50%: balanced accuracy, pairwise accuracy, AUROC.
  Use the ordinary machine-learning names in code, tables and reports. No vocabulary of other fields.
- **Operating threshold.** Fixed on development records before the test records are scored. Never chosen on the
  test records.
- **Noisy ground truth.** Whenever you produce ground truth yourself, evaluate every candidate on a fixed
  reference set of at least 300 items, disjoint from the items the method searches on, with per-item outcomes
  saved, twice. Three outcome classes from a paired bootstrap over reference items against the parent: improved
  or worse when the 95% interval of the difference excludes zero, otherwise no detectable change. With greedy
  decoding the two repeats are almost identical; they check serving nondeterminism, and the uncertainty that
  matters is the choice of items. Report every table twice: with the third class left out, and with it counted
  as "not improved".
- **A score that can move.** A cell (method, target, benchmark) is run only if the seed score of the target on
  the development items lies between 0.20 and 0.80, measured before any search. An adapter keeps what the
  method's own program does to obtain the final answer (reasoning, then a marked answer, scored on the extracted
  answer). The completion cap is chosen so that fewer than 5% of seed responses are cut; the share that is cut
  is reported in every run. A child whose text equals its parent is not a candidate.
- **By size of change.** Report by size of the true change, and separately for candidates that fail to run at
  all. A crash is an easy case and must not carry the headline number.
- **Two uses, reported separately.** Replace: the prediction is the decision, and the cost is one prediction.
  Filter: only the candidates predicted to improve are then evaluated for real, and the cost is one prediction
  plus the share of predicted positives times one evaluation. Compute the saving for each, and the number of real
  evaluations per true improvement found with the filter (1 / precision) and without it (1 / base rate). With a
  filter the saving cannot exceed about 1 / base rate when improvements must not be missed; say so with the
  measured numbers.
- **Paired comparisons.** Every predictor scores the same modifications, and every comparison between predictors,
  and between self and other, is paired on modifications.
- **No leakage.** A predictor prompt never contains the outcome it predicts or anything computed from it. Assert
  this in code for every prompt built.
- **Cost.** Log for every real evaluation and every prediction: prompt and completion tokens, and GPU seconds
  (seconds of the batch inside the lock divided by the number of requests in it, with the serving setting
  recorded). Real evaluations and predictions are costed under the same serving setting. The cost ratio between
  predicting and running is a result of the paper.
- **Roles.** Record three roles for every record: the proposer (who wrote the modification), the target (the model
  that runs under the modified system) and the predictor. They are separate factors.
- **Splits.** Development and test sets are fixed by seed before any prediction is made; prompts of our own are
  developed on development records only. Reproductions use the published prompts unchanged.
- Decoding is greedy unless a method requires sampling; then the seed scheme is fixed and logged, with distinct
  seeds for distinct samples.

## 5. Reporting

As SD4 section 7, plus `results/report_data.json`: every number of `REPORT.md` as a machine-readable cell with the
script and input hashes that produced it. Stage markers on the last line of `STATE.md`: `WAITING_GPU`,
`WAITING_APPROVAL`. The driver stops only on the file `queue/DRIVER_STOP`, which the main line creates; never create it. Before any stop, make sure a GPU job that needs no decision is queued if
one exists; an idle GPU with work waiting on a question is the failure to avoid.

`QUESTIONS.md` holds only entries that need a decision of the main line, each ending with the decision asked for.
Notes, qualifications and things already applied go to `STATE.md` and `REPORT.md`; the main line reads both.

**Rounds and scope of the code.** The CPU work of a round is what `CODEX_GOAL.md` lists. When none of it can
advance and the GPU work is queued, end the round with `WAITING_GPU`; do not look for other work. The runner and
the method adapters are finished when the tests of section 3 pass and one end-to-end run with a stub model
passes. Further handling of rare failures is added only after a real run failed on that exact case. Codex rounds
are a budget shared with the four SD4 loops.

**Keep the rounds cheap.** Codex usage is limited per time window; on 2026-11-20 it was used up, mostly by
rounds that only waited. A round that only waits writes at most three lines to `STATE.md` and no status, checksum
or validation files; the driver wakes you when an FCG job ends or `ANSWERS.md` changes. Append at most ten lines
to `STATE.md` per round. Read the last 120 lines of `STATE.md`, not the whole file. Do not reread `lit/` unless a
task needs a specific fact. Rebuild `REPORT.md` and re-verify its cells only when a result changed.
