S-s2 hit the same vLLM crash during update 7. The fallback differed by 0.410235 nats, above A60’s 0.001-nat limit.

Link 3 acquired the GPU lock and is reusing the saved update-7 rollouts. The scorer now saves completed batches and can restart once at the failed batch with identical inputs and settings. All 63 targeted CPU tests passed. The GPU recovery is still unverified. [Job log](/workspace/arr_swarm/logs/a25_e4_S-s2_link3.log)

`STATE.md` ends with `WAITING_GPU`. F-RU and F-GU remain next in order. [State](/workspace/arr_swarm/STATE.md)