Froze the A18 exclusions and released T2 scoring for the retained rows. The MathArena checker stays at the verified upstream pin. [Upstream commit](https://github.com/eth-sri/matharena/commit/d98156fa67822629b7554faabeeea5682f4ad0ca)

October ArXivMath failed 28 of 47 gold checks and is omitted from scoring and pooled results. August retains 56 of 57 items, training retains 2,404 of 2,405, and all 200 development items remain eligible. [Frozen exclusions](/workspace/arr_swarm/plan/matharena_gold_exclusions.json) · [Smoke report](/workspace/arr_swarm/SMOKE_REPORT.md)

All 18 CPU tests passed. Gemma smoke is active and will hand off to the Qwen I4 retry, then T2 smoke. `STATE.md` ends with `WAITING_GPU`.