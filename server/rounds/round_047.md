Completed all three Amendment 07c CPU tables. Verified 376 report hashes and all 16 swarm CPU tests. [Smoke report](/workspace/arr_swarm/SMOKE_V2_REPORT.md)

The first T1 forward replay reproduced the original log-probability discrepancy exactly. The remaining replay checks are running, and matched timing is staged after T5 smoke.

Qwen BrowseComp-Plus saved one of three repeats before timing out. I fixed the judge request error, verified that all 60 prompts fit, and queued the retry. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.