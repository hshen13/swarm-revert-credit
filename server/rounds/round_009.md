The independent Qwen smoke resumed after the timeout and is running under the GPU lock. Gemma-4-31B passed CPU preflight, and all 35 CPU tests passed. [Smoke report](/workspace/arr_swarm/SMOKE_REPORT.md)

Prepared the pinned ArXivMath and SmallMath splits. The ArXivMath training data had zero rows sourced from papers in the monthly tests. T2 scoring is held under Q12 because MathArena’s parser passes model output to SymPy’s `eval`-based conversion. [Data manifest](/workspace/arr_swarm/data/arxivmath_training/manifest.json) · [Q12](/workspace/arr_swarm/QUESTIONS.md:36)

The resumable baseline training driver passed CPU checks for the revised time budget and checkpoint recovery. GPU validation remains pending. [STATE.md](/workspace/arr_swarm/STATE.md) ends with `WAITING_GPU`.