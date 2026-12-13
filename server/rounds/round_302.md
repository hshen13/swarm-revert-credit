Amendment 27 CPU preparation is complete and recorded in the [grid report](/workspace/arr_swarm/GRID_REPORT.md). All 161 CPU tests passed, including byte-for-byte replay of 128 saved MuSiQue rollouts.

- Built 128 scheduled HotpotQA training rows, 50 development rows, and 300 held-out rows. At width 16, six readers receive empty hands. HotpotQA training initialization awaits the ruling on [Q44](/workspace/arr_swarm/QUESTIONS.md).
- BrowseComp-Plus BM25 recall@32 averaged **6.80%**. Of 168 queries, 49 retrieved at least one labeled evidence document and one retrieved all labeled evidence. The seed-0 draw used numerically sorted query IDs. [Per-query recall](/workspace/arr_swarm/results/a27/browsecomp_recall.json)
- Rendered Qwen3.8 prompts on representative rows from all three benchmarks and on the eight MuSiQue fit-smoke tasks. [Prompt preflight](/workspace/arr_swarm/results/a27/qwen38_prompts.json)

The priority reproduction job holds the GPU. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.