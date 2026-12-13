# Reproduction

You can inspect the included results or run new experiments. Run commands from
the repository root unless a step changes directories.

## Verification

### Packaged Results

Use Python 3.13. No additional packages or API keys are needed:

```sh
python -B -m experiments.coding results
python -B -m experiments.joint results
python -B -m experiments.math results
python -B -m experiments.forecast results
```

Each command reads the included JSON/CSV files and prints a numerical summary.
AUBC and token counts are reported in unscaled units. The Coding, Joint and Math
summaries include mean and median estimated token costs per run.

**Coding.** Reports the saved main and ablation statistics from the
[Coding results](../results/coding/). Descendant quality is recomputed from
[preliminary evaluation records](../results/coding/descendant_generations.csv)
over all 40 generations per run, including zero-solve generations. The command
reports median resolve rates and full-evaluation fractions over five runs per
method. [The result table](../results/coding/descendant_quality.json) records
the task set, definitions and archive hashes. Online prediction losses are recomputed
from [generation rows](../results/coding/evolution_generations.csv), averaged
within each deployed IDM version. [Evolution data](../results/coding/evolution.json)
contains the trajectory and lineage. The [revision](../results/coding/revision_case.json)
and [IDM learning](../results/coding/idm_learning_case.json) cases include feedback,
observed outcomes and code changes.

**Joint.** Recomputes generation and token AUBC medians from the
[per-run table](../results/joint/aubc_runs.csv). The modification-information
comparison uses [paired normal and No-diff losses](../results/joint/modification_pairs.csv).
For each metric, the reduction is `100 * (mean(no_diff) - mean(normal)) / mean(no_diff)`.
Joint loss averages the two domains before this calculation. The
[Paper Review revision case](../results/joint/revision_case.json) records feedback
and code changes from an earlier joint batch.

**Math.** Recomputes generation and token AUBC medians from the
[per-run table](../results/math/aubc_runs.csv) and reports held-out accuracy from
the [main results](../results/math/main.json).

**Forecast.** Recomputes the candidate-improvement count and fixed-case loss
reductions from the [comparison tables](../results/forecast/). Candidate losses
use subsequent validation records. Fixed-case curves compare deployed versions
on generations 1--5 of one run per domain. They are illustrative examples: the
runs, and the retained forecast where a version was forecast more than once,
were chosen after inspecting losses, so the curves are not averages over runs
or repeats.

[Provenance](../results/provenance.json) identifies the 50 selected runs.
These commands use saved results rather than rerunning evaluations or forecasts.

### Plotting

Install the [dependencies](../README.md#setup), then redraw the Coding main figure
into a new directory:

```sh
python -B -m experiments.coding results --plot outputs/coding-main
```

This writes a PDF, PNG, preview and layout validation report. The redraw command
covers the Coding main figure. Other figures are included as PDFs with their
result data.

## Run Experiments

Install the [dependencies](../README.md#setup) before preparing an experiment.
Use fresh output directories and keep API keys in the environment.

### Environment

Experiments require Docker and a configured Git identity. For Math, build the CPU image:

```sh
docker build -t idm-cpu .
```

Coding builds its controller and Polyglot task images during execution.
Joint requires NVIDIA drivers, NVIDIA Container Toolkit, and a GPU image:

```sh
docker build -f Dockerfile.joint \
  --build-arg GENESIS_REF=596107042c04a5dec39eeb83164071213427ca6b -t idm-joint .
```

This uses the Genesis revision recorded in the historical runtime. The image
makes its unused Madrona batch renderer optional to retain Torch 2.6 and CUDA
12.4 for V100 GPUs. Genesis source code is unchanged. Ensure its Go2 assets are
available, then pass the built image through `--image`.
Genesis emits a Torch-version support warning with this historical combination.
Joint/Math do not build images automatically. Robotics requires the GPU image.

### Inputs

Data preparation uses no model calls. Registered splits and hashes are in
[experiments/coding/polyglot.json](../experiments/coding/polyglot.json),
[experiments/_shared/task_splits.json](../experiments/_shared/task_splits.json), and
[experiments/_shared/sources.json](../experiments/_shared/sources.json).

#### Paper And Math

```sh
git clone https://github.com/facebookresearch/HyperAgents.git /path/to/upstream
git -C /path/to/upstream checkout 9d080848e46b6627357846824d4a9febb5202ed1
python -B -m experiments.prepare_inputs --setting joint \
  --source /path/to/upstream/domains/paper_review/dataset.csv --output /path/to/paper-data

curl -fL https://raw.githubusercontent.com/google-deepmind/superhuman/c1ee02e03d4cdb2ab21cd01ac927d895f5287fc8/imobench/gradingbench.csv \
  -o /path/to/gradingbench.csv
python -B -m experiments.prepare_inputs --setting math \
  --source /path/to/gradingbench.csv --output /path/to/math-data
```

The tool checks registered IDs, order and hashes, then writes train/validation
CSVs under `domains/paper_review/` or `domains/imo/`. Pass its output directory
as `--data-root`. Upstream dataset licenses apply.

#### Coding

Prepare the [Polyglot benchmark](https://github.com/Aider-AI/polyglot-benchmark)
in a disposable engine copy, not an existing experiment:

```sh
cp -R experiments/coding/runtime /path/to/benchmark-setup
cp -R agent /path/to/benchmark-setup/
mkdir -p /path/to/benchmark-setup/domains
cp -R domains/polyglot /path/to/benchmark-setup/domains/
cd /path/to/benchmark-setup
python -B -m domains.polyglot.prepare_polyglot_dataset
```

Use `/path/to/benchmark-setup/domains/polyglot` as `--benchmark-root`, then
return to the repository root. This prepares data and task repositories without evaluation.

#### Initialization

Extract the bundled [measured initial outcomes](../initialization.json), without reevaluation:

```sh
python -B -m experiments.prepare_inputs --setting coding --initialization --output /path/to/coding-initial
python -B -m experiments.prepare_inputs --setting math --initialization --output /path/to/math-initial
python -B -m experiments.prepare_inputs --setting joint --initialization \
  --method selective_idm --seed 701 --output /path/to/joint-initial
```

Pass the output as `--initial-template`. Coding starts from 8/59 resolved tasks.
For Joint, match the method and seed to the launch command. The bundle contains
scores and outcomes, not full historical context or the transferred IDM.
External full templates are also accepted.

### Providers

| Setting | Meta / IDM | Task |
|---|---|---|
| Coding | `anthropic/claude-sonnet-4-6` | `openai/o3-mini-2025-01-31` |
| Joint | `openai/gpt-5.4-2026-03-05` | Paper: `openai/gpt-4o-2024-11-20`<br>Robotics: `openai/gpt-5.4-2026-03-05` |
| Math | `openai/gpt-5.4-2026-03-05` | `openai/gpt-4o-2024-11-20` |

Set `OPENAI_API_KEY` and, for Coding, `ANTHROPIC_API_KEY`. Native tool calling
is enabled. Joint/Math use high reasoning effort and a 32768 completion-token
limit. GPT-5.4 endpoints must support the Responses API. Model overrides change
the experimental configuration.

No proxy is required. Optional endpoints use `OPENAI_BASE_URL` (including `/v1`)
or `--api-base-url`, and separately `ANTHROPIC_BASE_URL`. For addresses reachable
inside Docker, use `CONTAINER_OPENAI_BASE_URL` or `--container-api-base-url`,
and `CONTAINER_ANTHROPIC_BASE_URL`. Container loopback is not the host.

### Launch

Commands below print plans without creating runs:

```sh
python -B -m experiments.coding run \
  --method selective_idm --seed 601 --output /path/to/new-coding-run \
  --benchmark-root /path/to/benchmark-setup/domains/polyglot \
  --initial-template /path/to/coding-initial

python -B -m experiments.joint run \
  --method selective_idm --seed 701 --output /path/to/new-joint-run \
  --data-root /path/to/paper-data --initial-template /path/to/joint-initial \
  --image idm-joint --device 0

python -B -m experiments.math run \
  --method transferred_idm --seed 801 --output /path/to/new-math-run \
  --data-root /path/to/math-data --initial-template /path/to/math-initial \
  --image idm-cpu
```

Add `--execute` to start, or `--execute --resume` to resume a matching run.
Transferred IDM carries only the evolved program, with fresh calibration and history.

### Runtime Sources

Each run gets its own copy of the code. Resumed runs keep that copy.
Joint/Math use the [source manifest](../experiments/_shared/sources.json) to
assemble and verify it.
