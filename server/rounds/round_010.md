Qwen’s detached smoke job is still running APPS. The [smoke report](/workspace/arr_swarm/SMOKE_REPORT.md) now includes the completed HiddenBench rows and APPS I0, which solved 0 of 8 problems and cut 1 response.

The chain advances to Gemma-4-12B, then retries Qwen MuSiQue I4 at a 6,144-token turn cap after the 4,096-token cap cut 1 of 16 turns. All 16 swarm CPU tests passed. The retry and automatic smoke-to-pilot handoff await GPU validation.

T2 scoring remains held under [Q12](/workspace/arr_swarm/QUESTIONS.md:36). [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.