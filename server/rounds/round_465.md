Amendment 35 is staged to run after H2 closes and before Amendment 28. H2 link 4 is still running with eight saved results.

The [CPU check](/workspace/arr_swarm/results/a35/request_check.json) verified 2,100 request pairs that differ only in the token cap. Of those, 2,000 also matched saved call metadata. The remaining 100 were reconstructed from the original dev50 settings. All 32 focused CPU tests passed.

The [plan](/workspace/arr_swarm/results/a35/plan.json) estimates 17.6 GPU-hours conservatively. The dispatcher enforces the registered 10-hour cap and preserves partial results. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.