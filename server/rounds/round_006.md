Applied A12 in the [smoke report](/workspace/arr_swarm/SMOKE_REPORT.md). Both fixed-budget thinking rows now show `INFO` with their original parse and cut rates.

Qwen’s MuSiQue I4 row still fails the cut gate. It cut 3 of 16 intermediate turns at 2,048 tokens. I enabled a 4,096-token trial and verified the cap escalation on CPU. The GPU replay is pending. All 16 swarm CPU tests passed.

Gemma-4-26B passed CPU preflight. Gemma-4-31B preflight and Qwen’s qualified smoke are running. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.