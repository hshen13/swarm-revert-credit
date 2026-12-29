# Swarm runtime

`code/.venv` uses CPython 3.10.19 and exposes the read-only packages in
`/workspace/arr_shared/venv_v26` through `swarm-base.pth`. The shared stack
provides vLLM 0.30.0+cu129, torch 2.13.0+cu129, and Transformers 5.17.0.

Workspace packages pinned for training, data preparation, and statistics

| Package | Version |
|---|---|
| accelerate | 1.15.0 |
| einops | 0.8.2 |
| fla-core | 0.5.2 |
| flash-linear-attention | 0.5.2 |
| joblib | 1.5.3 |
| peft | 0.21.2 |
| psutil | 7.2.2 |
| pyarrow | 23.0.1 |
| scikit-learn | 1.7.2 |
| scipy | 1.15.3 |
| threadpoolctl | 3.6.0 |

The MathArena sandbox runs distribution Python 3.10.12 with its own dependency
directory at `code/.venv/matharena-runtime`. The runtime exposes only the pinned
MathArena source and these checker dependencies to the confined interpreter.

| Package | Version |
|---|---|
| antlr4-python3-runtime | 4.11.0 |
| loguru | 0.7.3 |
| mpmath | 1.3.0 |
| regex | 2026.9.10 |
| sympy | 1.14.0 |
