Implemented A02’s fixed sample count for I1-tok and R1. The provisional Qwen3.5-9B MuSiQue count is 89 samples per episode. All 8 CPU tests passed, and Gemma-4-12B passed CPU preflight.

Qwen retained MuSiQue for T1 at 34% exact match on 50 development items. Its initial MATH run hit the cap on 37 of 50 responses. The detached chain is set to run Gemma inference, development cap reruns, and Qwen speed smoke. Fixed-budget cut handling is open in [Q04](/workspace/arr_swarm/QUESTIONS.md).

Stage 0 remains open. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.