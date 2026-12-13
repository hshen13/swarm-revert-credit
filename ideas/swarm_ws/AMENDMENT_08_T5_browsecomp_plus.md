# Amendment 08: task T5 (BrowseComp-Plus), preparation and smoke only

Registered before any model output on this task exists. No registered arm, cap or split of T1, T2, T4 changes.

## 0. Why

OURS v2 (amendment 07) divides a task into parts. Hard math and code problems rarely split into more than a few parts. T5 is a research-style task over a fixed corpus whose questions split into many search lines, so the division of labour can be tested at larger K.

## 1. Data and handling

- Location: `data/raw/browsecomp_plus/queries` (Hugging Face `Tevatron/browsecomp-plus`, six parquet files) and `data/raw/browsecomp_plus/corpus` (`Tevatron/browsecomp-plus-corpus`, seven parquet files). Public, MIT licence, downloaded by the main line on 2026-11-28 with the author's approval. `data/raw/browsecomp_plus/MANIFEST.json` holds sizes and SHA-256 of every file. Paper: arXiv 2508.06600.
- The queries are published in obfuscated form, with the note that benchmark data must never appear as plain text online. Rules:
  1. De-obfuscate only into `data/browsecomp_plus/` on this machine, with the snippet in the dataset card (`queries/README.md`). Read that snippet before running it; it must not need the network.
  2. De-obfuscated queries, answers and documents never go into a git repository, an archive that leaves this machine, a report, or a prompt sent to any service outside this machine.
  3. Reports and logs that are copied elsewhere quote ids only (`query_id`, `docid`), never query, answer or document text.
- No other download for this task without asking, except a pure-Python BM25 package installed into the workspace venv and pinned in `code/ENV.md`.

## 2. Split (fixed now)

Sort the queries by the SHA-256 of `query_id` in ascending order. The first 300 are test, the next 100 development, the rest train. Write the three id lists to `plan/t5_split.json` with its SHA-256 before any model sees a query. Test is not used in this amendment. A result on this split is not the official full-set number; every table says so.

## 3. Retrieval tools

- BM25 index over the corpus text, built once on CPU.
- `search(query)` returns the top 5 documents: docid and the first 512 tokens of text.
- `get_document(docid, part)` returns a window of 1,024 tokens of that document.
- Before any model run: with the query text itself as the search string, report recall of the gold evidence documents at 5 and at 100 on the development split.

## 4. Scoring

The registered judge model (qwen38) with the judge prompt of the paper, read from arXiv 2508.06600 and quoted in `plan/t5_judge_prompt.txt` with its source; the judge sees the reference answer only at scoring time. Second column: normalised exact match. The paper used a different judge model; say so next to every number.

## 5. Smoke cells

Development split, the first 30 queries of the development list, qwen35_9b and gemma4_12b.

- **I0-tool.** One agent in a tool loop with the two tools, at most 20 tool calls, the registered per-turn cap of T2.
- **I6.** Structure of amendment 07. Plan: K <= 8 search lines, each with the acceptance questions "Does the card cite a docid that was opened?" and "Does the cited text state the fact the card claims?". Parts: sub-agents with the same two tools, at most 6 tool calls each, n = 1; the card is at most 256 tokens and must cite docids. Check by probe, one redo round, merge.

Report (`SMOKE_V2_REPORT.md`, section T5): accuracy by both scorers, tool calls, tokens and seconds per phase, K, redo share, the share of gold evidence docids that were opened, and the speed ratio as in amendment 07 section 4. Ids only in anything that leaves the machine.

## 6. Cap and order

3 GPU-hours, plus CPU time for the index. It runs after cell S2 of amendment 07 has passed on T1 with qwen35_9b. It must not interrupt a running job. No WAITING_APPROVAL; questions go to QUESTIONS.md.

Not in this amendment: training on T5, the test split, the large bases.
