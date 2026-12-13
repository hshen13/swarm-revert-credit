# Swarm smoke and baseline pilots

Run commands from the workspace root. The environment is described in [ENV.md](ENV.md).

- Prepare development and held-out data with `PYTHONPATH=code code/.venv/bin/python -B -m swarm.prepare_data musique math hiddenbench hotpot`.
- Run CPU tests with `CUDA_VISIBLE_DEVICES='' PYTHONPATH=code code/.venv/bin/python -B -m unittest discover -s code/tests -v`.
- The first inference smoke link is `queue/smoke_inference.sh`. Submit it through the shared detached launcher. It runs the full checkpoint CPU preflight before the shared model manager requests the GPU ticket. Logs are under `logs/`, results under `results/smoke/inference/`, and exit codes under `queue/`.

MuSiQue uses the 200 development and 500 held-out items drawn from its labeled validation source split. HotpotQA distractor is materialized for the preregistered T1 fallback decision. HiddenBench has eight seeded smoke items and 57 separate held-out items. Source pins and hashes are in each dataset's manifest.

A15 defines T2 using ArXivMath, AIME26, HMMT26 and SmallMath. `PYTHONPATH=code code/.venv/bin/python -B -m swarm.prepare_matharena` rebuilds the ArXivMath and SmallMath partitions from pinned files in `data/raw/matharena/`. The ArXivMath training manifest records each row's licence and the exclusions based on test source papers. A16 runs the pinned MathArena checker inside the coding sandbox. `PYTHONPATH=code code/.venv/bin/python -B -m swarm.matharena_score` checks gold answers against themselves and records failing IDs in `results/runner/t2/gold_check.json`. A18 freezes those IDs in `plan/matharena_gold_exclusions.json` through the same command with `--freeze-exclusions`. Scoring uses the retained rows and omits any test set with over 10% gold failures.

During generation, a batch covers a round across all problems and episodes in the workload. Timing uses the interval between the first request and final response. Per-request GPU seconds are residence time inside the lock and can overlap. Use the workload interval for aggregate GPU cost. The model load and warmup have their own measurements.

The first GPU link exercises the inference structures and seed-score screening. It does not produce an S-A speed result, qualify an S-B cell until its thresholds are checked, or execute a training update.

The smoke entry points are `swarm.speed_smoke MODEL DATASET`, `swarm.credit_run POLICY [POLICY ...] JUDGE`,
`swarm.process_smoke MODEL`, and `swarm.train_smoke MODEL DATASET ARM`. Run them through the shared
detached fetch and lock wrappers. The independent S-C job uses eight saved T1 policy episodes per base,
one replay per counterfactual branch, the 32-post A/A check, and one U1 response-format probe. The
A11 ruling holds the amendment 03 training and grading jobs. The process job checks that a forced vLLM crash and a timeout leave their process
groups and the GPU free of child processes. Its successor tests that another job can acquire the lock. The speed
entry point uses a local U1 response and one counterfactual per branch on one seeded post per E4
episode. I1-tok and R1 share the fixed count in `plan/token_match/smoke/`, computed per
base and task from the eight paired I0 and I5 smoke episodes. Each R1 training problem
gets four groups of that many samples, with advantages normalized across all its samples.
The pilot replaces the provisional counts using 200 development problems.

The small-base inference chain continues through the `followup` and `speed` phases of
`queue/smoke_inference.sh`. Follow-up saves each development cap attempt under the model's
inference directory and records the selected or last attempted caps in `plan/smoke_caps/`.
Coding uses a 40,960-token context so the orchestrator can include its worker findings and the full readout allowance.
For a large base, the follow-up runs the qualified inference directly after CPU preflight, then queues its
speed smoke. The queue caps each smoke timeout using the time left under the 10 GPU-hour limit.

The speed job records the cold and primed fan-out measurements, the single-request decode rate at 1,024
context tokens, and the device's BF16 copy and matmul rates. E3 and E4 use the faster fan-out mode for
each agent count. Their workload totals include any prefix priming requests.

The credit module exposes `continue_round_subsets` for a batch of continuations from a single round.
Each branch preserves the preceding board and keeps its chosen slots in their original order. The CPU
suite checks empty, partial, and full subsets, common prompt prefixes, and final-round readout.

The final independent smoke link builds `SMOKE_REPORT.md` and starts P-1 with
`queue/pilot_independent.sh qwen35_9b seed`. To refresh the report after a new result, run
`PYTHONPATH=code code/.venv/bin/python -B -m swarm.smoke_report`.
The pilot chains the P-2 engine measurements through the shared detached launcher. Saved cap and dataset decisions
are under `plan/pilot/`. The small-base links then dispatch the A13 training pilots through
`queue/pilot_training.sh`. P-4 saves all three development comparisons and the selected learning rate.
P-5 saves costs for R1 through R8 on eligible Qwen T1 runs and measures R2 for the other eligible cells.
The last pilot link builds `PILOT_REPORT.md`. To refresh it after a new result, run
`PYTHONPATH=code code/.venv/bin/python -B -m swarm.pilot_report`.

`swarm.baseline_eval` saves untrained stage 2B evaluations in resumable batches and freezes each test
set's out-of-reach subset from its untrained I1-tok samples. Run the evaluation through the shared detached
GPU launcher. Run `freeze` on CPU after the complete vote evaluation has been saved.

`swarm.baseline_train` runs one stage 2B arm and seed under the detached GPU launcher. It resumes saved
adapters and AdamW state and evaluates development at the first completed 32-episode update reaching each
scheduled time point. It records the observed GPU seconds at each checkpoint and evaluates held-out sets once
the final checkpoint is saved. The module requires P-5 timing, the selected learning rate and frozen vote subsets.

The FastCodeGeass scorer runner and its support modules are under `code/fcg_runner/`, copied from `/workspace/arr_fcg/code/fcg/` for amendment A04. Its copied CPU probes import the workspace package and writer. Test output is under `results/runner/sandbox_probe/`.

## Division-of-labour smoke

Amendments 07, 07a and 07b register I6. The main protocol and training use
width 16. Qwen MuSiQue also measures widths four and eight on the same
development items. Each part round submits one batch for one task, with
slots allocated in plan order. The single-agent comparison submits one
sequence per task using the same serving settings.

The detached chain uses `queue/smoke_v2.sh` for every GPU hold.
`swarm.ours_v2_report` rebuilds the smoke report from completed outputs.
I6 smoke results are separate from the original stage 0 and pilot
measurements. The smoke uses the existing R2 smoke learning rate until
P-4 has selected a rate.

For BrowseComp-Plus, `swarm.browsecomp_data` builds the local corpus
index and freezes the split. The GPU chain uses the frozen development
recall check and the pinned judge prompt. Raw queries, tool transcripts,
token IDs that can reconstruct private text, and model logs stay under
`data/browsecomp_plus/`. Exportable metrics carry query and document
IDs, counts, timings and scores.
