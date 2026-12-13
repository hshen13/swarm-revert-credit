S-s2 still has six completed updates. The eager vLLM scorer crashed again at update 7, and the training-forward fallback exceeded A60’s 0.001-nat limit.

Queued link 4 to reuse the saved rollouts and split the failed scoring batch in two. All 27 targeted CPU tests passed. GPU recovery is pending. [Job log](/workspace/arr_swarm/logs/a25_e4_S-s2_link4.log) · [State](/workspace/arr_swarm/STATE.md)