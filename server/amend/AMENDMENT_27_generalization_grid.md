# Amendment 27 — Generalization grid: newer bases, established benchmarks

Gold labels are for measurement only and never enter training or the runtime. The hard rules, the A49 hold and the process rules are unchanged.

## 1. Why

All results so far come from one base (Qwen3.5-9B) on one benchmark (MuSiQue). The user ruled on 2026-12-08: use established benchmarks (those of the papers reproduced in `/workspace/repro_similar`) and the newest bases that run on this A800.

## 2. Bases

| Key | HF id | Released | Status on this A800 |
|---|---|---|---|
| qwen35_9b | Qwen/Qwen3.5-9B | 2026 | main base, as now |
| qwen38 | Qwen/Qwen3.8-27B | 2026-08 | cached; inference has run here; training fit not yet measured |
| nemotron35 | nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 | 2026-08-11 | ran the full arr_fcg inference chain here in November; deleted 2026-11-26 for disk |

- **When to fetch nemotron35.** Use `model_manager.py ensure` (the shared manager, 40 GB floor), and only after the repro_similar deadline (2026-12-09T16Z), so that its MAS-Gate stage keeps the disk. The bf16 snapshot is about 63.7 GB.
- **Not used, for recorded reasons.**
  - Qwen4-35B-A3B: its architecture `Qwen4MoeForConditionalGeneration` is in neither vLLM 0.30 nor transformers 5.17. The main line will revisit when a pip release supports it.
  - Inkling-2-Mini: vLLM rejects SM80, and the Transformers BF16 path ran out of memory (arr_fcg A31).
- **Thinking and references.** Swarm readers and answerer run with thinking off, as in stage D. The single-agent references are direct answer, default thinking and long thinking, as in Table 1, with long thinking on the first 100 held-out questions.

## 3. Benchmarks

| Benchmark | Role | Items | Evidence per item |
|---|---|---|---|
| MuSiQue | train and test | as now: training schedule, dev50, H300 | 20 paragraphs, as now |
| HotpotQA (distractor) | train and test | `data/hotpot` (prepared 2026-11-26). Training tasks from `train.jsonl` on the Amendment 22 schedule. dev50 = first 50 of `dev.jsonl`. H300 = first 300 of `test.jsonl`, in manifest order | the 10 given paragraphs |
| BrowseComp-Plus | out-of-task test only, as in MAS-Gate | 168 queries drawn with seed 0 from the 830 (MAS-Gate's 168 are not public) | BM25 top-32 from the local FTS5 index on the query text, each document cut to 512 tokens (MAS-Gate's cut), 2 per reader at width 16 |

- **Partition.** Use the stage-D partition rule (`policy_evidence_indices(WIDTH)`) unchanged on every benchmark. Report how many paragraphs each reader holds. If the rule does not define hands for 10 paragraphs and 16 readers, write a question. Do not change WIDTH.
- **BrowseComp-Plus.**
  - **Retrieval recall.** Report the share of each query's labelled evidence documents found in the top 32. This is the ceiling of any method here.
  - **Scoring.** Report exact match and F1 against the gold answer. As a secondary score, use the frozen judge of the T5 smoke (Qwen3.8-27B). For the qwen38 cell the judge is the same base model; say so in the report.
  - **Privacy.** The plain-text rule of Amendment 08 applies: de-obfuscated text never leaves this machine.
  - **Adapters.** Evaluate every trained adapter of §4 on it. No training uses BrowseComp-Plus.
- `data/raw/2wiki/dev.parquet` was fetched on 2026-12-08 and is not used here.

## 4. Arms

For each base and training benchmark (MuSiQue, HotpotQA):

| Base | Trained arms | Not trained |
|---|---|---|
| qwen35_9b (HotpotQA; MuSiQue exists) | ours, CCPO, MAGRPO, SHARP | untrained swarm, three single-agent references |
| qwen38 | ours, CCPO | untrained swarm, three single-agent references |
| nemotron35 | ours, CCPO | untrained swarm, three single-agent references |

- **"Ours"** is S or S-EC, fixed by a main-line answer after the E5b report and before any grid training run.
- **Hyperparameters are S's for every cell.** That means the Amendment 22 schedule, 8 updates × 8 optimizer steps, and S's LoRA configuration, loss and seeds. There is no per-cell tuning.
- **Memory settings only.** Settings that change memory and nothing else (gradient checkpointing, vLLM memory fraction, sleep mode, micro-batch size with the same effective batch) may differ by base. Record them. Anything that changes the algorithm needs a question.

## 5. Order

1. **Now, CPU only, while the GPU belongs to repro_similar:**
   - Remove the MuSiQue-only constants from the stage-D path, with the benchmark as a parameter. Existing MuSiQue outputs must reproduce byte for byte.
   - Build the HotpotQA rows in stage-D format.
   - Draw the 168 BrowseComp-Plus queries, retrieve their top 32 documents, and report retrieval recall.
   - Render prompts for qwen38.
   - Pass CPU tests.
2. **E5a** (Amendment 26), as A73 says: it runs when the lock is free, and repro_similar keeps priority until 2026-12-09T16Z.
3. **Fit smokes.**
   - For each of qwen38 and nemotron35, run one S update on 8 MuSiQue training tasks, with vLLM rollouts with the LoRA adapter, then the training step.
   - Report peak GPU memory, seconds per update, and whether the adapter changes vLLM outputs (the A42 check).
   - The cap is 4 GPU-h for both together.
   - If a base does not fit with memory settings alone, write a question and do not train it.
4. **E5b** (Amendment 26).
5. **Grid.** It starts only after `amend/A27_GRID_PREDICTIONS.md` is registered with its `.sha256` and `.REGISTERED_AT`, and after the main-line answer on "ours".
   - **Cell order:**
     1. qwen35_9b HotpotQA
     2. qwen38 MuSiQue
     3. nemotron35 MuSiQue
     4. qwen38 HotpotQA
     5. nemotron35 HotpotQA
     6. BrowseComp-Plus evaluation of every adapter and reference
   - **Caps:** 12 GPU-h per qwen35_9b cell, 20 GPU-h per larger cell, 110 GPU-h in total.

## 6. Report

`GRID_REPORT.md`, with one table per training benchmark in the format of Table 1:
- dev50 and H300 EM and F1;
- paired bootstrap intervals against the untrained swarm and against CCPO;
- seconds per question;
- completion tokens;
- wave-1-only EM;
- for MuSiQue, the relay columns from gold hops.

For HotpotQA, label woken holders by the supporting-fact titles (measurement only).

Also report:
- the BrowseComp-Plus table (EM, F1, judge accuracy, retrieval recall);
- GPU-hours per cell;
- memory settings per base.

After each part, record "Amendment 27 <part> recorded" in STATE.
