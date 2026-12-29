"""Amendment 11 B1–B3 with padded and shared-prefix replay of the same actions."""
import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch

from .information import Bootstrap
from .ours_v3 import read, source
from .ours_v3_credit import credit, rollout_signals
from .ours_v3_credit_train import batches_for_replay, replay_batch
from .ours_v4_stage_a import PRIME_OUT as PRIME_ROLLOUTS, PRIME_PLAN, row_path
from .ours_v4_stage_a import VALUE_OUT as VALUE_ROLLOUTS, VALUE_PLAN
from .policy import load_policy
from .prefix_replay import replay_tree
from .runtime import MODELS, ROOT, SEED, guarded, write_json
from .smoke_budget import gpu_holds
from .training import ppo_loss

BASE = "qwen35_9b"
OUT = ROOT / "results/replay_v4"
C1 = ROOT / "results/credit_v3" / BASE / "C1/update_1"
INPUT = C1 / "rollout.json"
BASELINE_STATS = OUT / "padded.json"
BASELINE_GRAD = OUT / "padded_gradient.safetensors"
TREE_STATS = OUT / "tree.json"
PRIME_OUT = ROOT / "results/replay_v4p"
VALUE_OUT = ROOT / "results/replay_v4pp"


def prime_inputs(*, value_only=False, replicated=False):
    plan, rollouts = (VALUE_PLAN, VALUE_ROLLOUTS) if value_only else (PRIME_PLAN, PRIME_ROLLOUTS)
    tasks = read(plan)["train"]
    return [row_path(BASE, "B2" if replicated else "A5", 16, p, out=rollouts)
            for p in (tasks[:32] if replicated else tasks)]


def prime_actions(paths):
    actions = {}
    for path in paths:
        row = read(path)
        groups = []
        for episode in row.get("rollouts", [row]):
            writes = [w for wave in episode["waves"] for w in wave["readers"] if w["used"]]
            assert writes
            local = [float(w["check"] == "posted") for w in writes]
            center = sum(local) / len(local)
            groups.append([(w["call"], value - center)
                           for w, value in zip(writes, local, strict=True) if w["call"]["completion_ids"]])
        actions[row["problem"]] = groups
    return actions


def rollouts_by_task():
    tasks = defaultdict(list)
    for rollout in read(INPUT)["rows"]:
        tasks[rollout["problem"]].append(rollout)
    actions = {}
    for key, rollouts in tasks.items():
        assert len(rollouts) == 4
        offset, groups = 0, []
        signals = credit(rollouts, "C1")
        for row in rollouts:
            count = len(rollout_signals(row))
            groups.append([(w["call"], coef) for w, coef in signals[offset:offset + count]
                           if w["call"]["completion_ids"]])
            offset += count
        assert offset == len(signals)
        actions[key] = groups
    assert sum(len(group) for task in actions.values() for group in task) == read(C1 / "summary.json")["actions"]
    return actions


def objective(logp, mask, batch):
    padded = logp.shape[1]
    old = torch.tensor([call["sample_logprobs"] + [0.0] * (padded - len(call["sample_logprobs"]))
                        for call, _ in batch], device=logp.device)
    advantages = torch.tensor([coef for _, coef in batch], device=logp.device)[:, None]
    return ppo_loss(logp[mask], old[mask], advantages.expand_as(logp)[mask]).sum()


def flat_gradient(parameters):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten()
                      for p in parameters]).float()


def variance_components(ids, means, within, *, rollouts=None):
    """Exact traces from a task-mean Gram matrix and per-task within-rollout traces."""
    bootstrap = Bootstrap.create(ids)
    lookup = {key: i for i, key in enumerate(ids)}
    order = [lookup[key] for key in bootstrap.problems]
    size = len(order)
    gram = np.zeros((size, size), dtype=np.float64)
    for start in range(0, len(means[0]), 131072):
        block = np.stack([means[index][start:start + 131072] for index in order]).astype(np.float64)
        gram += block @ block.T
    within = np.asarray(within)[order]
    counts = np.stack([(bootstrap.draws == index).sum(axis=1) for index in range(size)], axis=1)
    all_tasks = np.ones((1, size))
    weights = np.concatenate([all_tasks, counts])
    mean_trace = (weights @ gram.diagonal() - ((weights @ gram) * weights).sum(axis=1) / size) / (size - 1)
    v = weights @ within / size
    a = mean_trace - v / rollouts if rollouts else mean_trace
    ratio = np.divide(v, a, out=np.full_like(v, np.nan), where=a > 0)
    g = np.maximum(1.0, np.sqrt(0.74 * ratio))

    def record(values):
        sampled = values[1:][np.isfinite(values[1:])]
        return {"estimate": float(values[0]) if np.isfinite(values[0]) else None,
                "ci95": np.quantile(sampled, [0.025, 0.975]).tolist() if len(sampled) else None}

    return {"A": record(a), "V": record(v), "V_over_A": record(ratio), "G_star": record(g),
            **({"sample_task_mean_trace": record(mean_trace), "rollouts_per_task": rollouts} if rollouts else {}),
            "c0_over_c1": 0.74, "bootstrap_draws": len(bootstrap.draws), "seed": SEED, "projection": "exact"}


def padded(policy, actions, parameters, pad, out, *, variance_only=False):
    from safetensors.torch import save_file

    means, within = [], []
    total_gradient = torch.zeros(sum(p.numel() for p in parameters), device=policy.device)
    seconds, loss_sum, tokens = 0.0, 0.0, 0
    torch.cuda.reset_peak_memory_stats()
    for problem, groups in actions.items():
        mean_gradient = torch.zeros_like(total_gradient)
        sq = 0.0
        for rollout in groups:
            started = monotonic()
            policy.zero_grad(set_to_none=True)
            for batch in batches_for_replay(rollout):
                logp, old, mask = replay_batch(policy, batch, pad)
                coefficients = torch.tensor([coef for _, coef in batch], device=policy.device)[:, None]
                loss = ppo_loss(logp[mask], old[mask], coefficients.expand_as(logp)[mask]).sum()
                loss.backward()
                loss_sum += float(loss.detach())
                tokens += len(batch) * max(len(c["prompt_ids"]) + len(c["completion_ids"]) for c, _ in batch)
            torch.cuda.synchronize()
            seconds += monotonic() - started
            grad = flat_gradient(parameters)
            mean_gradient += grad
            sq += float(grad.square().sum())
        total_gradient += mean_gradient
        mean_gradient /= len(groups)
        if len(groups) > 1:
            within.append(max(0.0, (sq - len(groups) * float(mean_gradient.square().sum())) / (len(groups) - 1)))
            means.append(mean_gradient.cpu().numpy())
        print(f"Padded replay saved gradient statistics for {problem}", flush=True)
    peak = torch.cuda.max_memory_allocated()
    analysis_start = monotonic()
    variance = (variance_components(list(actions), means, within, rollouts=4 if variance_only else None)
                if len(within) == len(actions) else
                {"reason": "Each task has one A5′ rollout. Task and within-task gradient variances cannot be separated."})
    if not variance_only:
        destination = out / BASELINE_GRAD.name
        temporary = destination.with_suffix(".tmp")
        save_file({"gradient": total_gradient.cpu()}, str(temporary))
        temporary.replace(destination)
    write_json(out / ("variance.json" if variance_only else BASELINE_STATS.name), {
        "seconds": seconds, "peak_gpu_bytes": peak, "loss": loss_sum,
        "computed_tokens": tokens, "variance": variance, "variance_cpu_seconds": monotonic() - analysis_start,
        **({"saved_c1_loss": read(C1 / "summary.json")["loss_sum"]} if out == OUT else {}),
    })


def tree(policy, actions, parameters, pad, out):
    from safetensors.torch import load_file

    policy.zero_grad(set_to_none=True)
    policy.gradient_checkpointing_disable()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    seconds, loss, tokens = 0.0, 0.0, 0
    for problem, groups in actions.items():
        started = monotonic()
        value, count = replay_tree(policy, [action for group in groups for action in group], pad, objective)
        torch.cuda.synchronize()
        seconds += monotonic() - started
        loss += value
        tokens += count
        print(f"Prefix tree replay completed {problem}", flush=True)
    peak = torch.cuda.max_memory_allocated()
    actual = flat_gradient(parameters).cpu()
    prior = load_file(str(out / BASELINE_GRAD.name))["gradient"]
    cosine = torch.nn.functional.cosine_similarity(actual, prior, dim=0).item()
    difference = loss - read(out / BASELINE_STATS.name)["loss"]
    write_json(out / TREE_STATS.name, {"seconds": seconds, "peak_gpu_bytes": peak, "computed_tokens": tokens,
                            "loss": loss, "loss_difference": difference, "gradient_cosine": cosine,
                            "passed": cosine >= 0.999})


def run(*, prime=False, value_only=False, replicated=False):
    out = VALUE_OUT if value_only else PRIME_OUT if prime else OUT
    if (out / ("variance.json" if replicated else TREE_STATS.name)).is_file():
        return
    if prime or value_only:
        paths = prime_inputs(value_only=value_only, replicated=replicated)
        if not all(path.is_file() for path in paths):
            raise SystemExit("Stage B requires the complete Qwen A5′ input batch")
        actions = prime_actions(paths)
    else:
        paths = [INPUT]
        actions = rollouts_by_task()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED + 1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(min(1, 76_000_000_000 / torch.cuda.get_device_properties(0).total_memory))
    started = monotonic()
    policy = load_policy(BASE, "cuda").train()
    parameters = [p for p in policy.parameters() if p.requires_grad]
    config = policy.config.get_text_config()
    pad = config.pad_token_id
    if pad is None:
        pad = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
    write_json(out / ("variance_run.json" if replicated else "run.json"),
               {"model": BASE, "revision": MODELS[BASE]["revision"],
                                  "load_seconds": monotonic() - started, "rollouts": [source(path) for path in paths],
                                  "tasks": len(actions), "trajectories": sum(map(len, actions.values())),
                                  "reader_outputs": sum(len(g) for rr in actions.values() for g in rr),
                                  "credit": "within-rollout centered machine check on used outputs"
                                  if prime or value_only else "saved C1",
                                  "torch": torch.__version__, "transformers": version("transformers"),
                                  "seed": SEED + 1, "dtype": str(policy.dtype)})
    if replicated:
        padded(policy, actions, parameters, pad, out, variance_only=True)
        return
    if not (out / BASELINE_STATS.name).is_file():
        padded(policy, actions, parameters, pad, out)
    tree(policy, actions, parameters, pad, out)


def activation_support(*, prime=False, value_only=False):
    vllm = Path(find_spec("vllm").origin).parent
    request = vllm / "lora/request.py"
    batch = vllm / "v1/worker/gpu_input_batch.py"
    request_source, batch_source = request.read_text(), batch.read_text()
    assert "alora" not in request_source.lower() and "req_lora_mapping.repeat(num_scheduled_tokens)" in batch_source
    write_json((VALUE_OUT if value_only else PRIME_OUT if prime else OUT) / "output_only.json", {
        "vllm": version("vllm"), "supported": False,
        "sources": {str(path): sha256(path.read_bytes()).hexdigest() for path in (request, batch)},
        "reason": "LoRA is set on the request and applied to all of its scheduled input tokens, including prefill.",
    })


def report(*, prime=False, value_only=False):
    out = VALUE_OUT if value_only else PRIME_OUT if prime else OUT
    paths = [out / name for name in ("run.json", "padded.json", "tree.json", "output_only.json",
                                     "variance_run.json", "variance.json")]
    data = {path.stem: read(path) for path in paths if path.is_file()}
    if not data:
        return
    holds = list(gpu_holds(ROOT / "logs", f"{out.name}_qwen35_9b*.log"))
    scripts = [Path(__file__), Path(__file__).with_name("prefix_replay.py"),
               Path(__file__).with_name("ours_v3_credit_train.py"), Path(__file__).with_name("ours_v3_credit.py")]
    if value_only:
        rollout_paths = [VALUE_PLAN, *prime_inputs(value_only=True), *prime_inputs(value_only=True, replicated=True)]
        prior_logs = list(gpu_holds(ROOT / "logs", "replay_v4_qwen35_9b*.log"))
        data["superseded_i8_lock_seconds"] = sum((stop - start).total_seconds() for _, start, stop in prior_logs)
        data["stage_b_cap_seconds"] = 3600
        rollout_paths.extend(path for path, _, _ in prior_logs)
        for phase, prefix in (("B1", "Prefix tree replay completed "),
                              ("B2", "Padded replay saved gradient statistics for ")):
            log = ROOT / "logs" / f"{out.name}_{BASE}_{phase}.log"
            if not log.is_file():
                continue
            contents = log.read_text()
            if matches := re.findall(r"^\[gpu_run .*?\] done rc=(\d+):", contents, re.MULTILINE):
                completed = {line.removeprefix(prefix) for line in contents.splitlines() if line.startswith(prefix)}
                outcome = {"exit_code": int(matches[-1]), "tasks_completed": len(completed)}
                if phase == "B1" and "fused_recurrent.py" in contents and "NotImplementedError: Backward pass" in contents:
                    outcome["failure"] = "The fused recurrent delta-rule kernel does not implement backward."
                data[f"{phase.lower()}_outcome"] = outcome
    else:
        rollout_paths = [PRIME_PLAN, *prime_inputs()] if prime else [INPUT, C1 / "summary.json"]
    data.update(inputs=[source(path) for path in [*rollout_paths, *paths, *(p for p, _, _ in holds)]
                        if path.is_file()], scripts=[source(path) for path in scripts],
                lock_seconds=sum((stop - start).total_seconds() for _, start, stop in holds))
    report_data = ROOT / "results/report_data.json"
    previous = read(report_data) if report_data.is_file() else {}
    if previous.get(out.name) == data:
        return
    interface = "I8″" if value_only else "I8′" if prime else "I8"
    lines = [f"# {interface} replay", ""]
    if value_only:
        lines.extend([f'The earlier I8 replay was stopped after {data["superseded_i8_lock_seconds"]:.0f} GPU-lock '
                      'seconds when A37 replaced its input batch. Neither B1 pass had completed, leaving its table empty.', ""])
    if run_data := data.get("run"):
        lines.extend([f'{run_data["model"]}, {run_data["reader_outputs"]} reader outputs across '
                      f'{run_data["trajectories"]} rollouts of {run_data["tasks"]} tasks. '
                      f'Transformers {run_data["transformers"]}, {run_data["dtype"]}. '
                      f'Model load took {run_data["load_seconds"]:.1f} seconds.', ""])
        if prime or value_only:
            lines.extend([f'Both replay paths use {run_data["credit"]}.', ""])
    lines.extend(["| Replay | Loss | Forward tokens | Seconds | Peak allocated GB |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for name in ("padded", "tree"):
        if row := data.get(name):
            lines.append(f'| {name} | {row["loss"]:.6f} | {row["computed_tokens"]} | '
                         f'{row["seconds"]:.1f} | {row["peak_gpu_bytes"] / 1e9:.2f} |')
    if comparison := data.get("tree"):
        lines.extend(["", f'LoRA gradient cosine {comparison["gradient_cosine"]:.6f}. '
                      f'Tree minus padded loss {comparison["loss_difference"]:.6f}. '
                      f'B1 {"passed" if comparison["passed"] else "failed"} the 0.999 cosine threshold.'])
    elif outcome := data.get("b1_outcome"):
        lines.extend(["", f'The B1 prefix-tree pass exited {outcome["exit_code"]} after '
                      f'{outcome["tasks_completed"]} completed tasks. '
                      f'{outcome.get("failure", "Gradient parity is unavailable.")} '
                      'The registered Stage C fallback is padded replay.'])
    if prime:
        lines.extend(["", "## Gradient variance", "",
                      "B2 is undefined with one A5′ rollout per task. Estimating V/A requires independent "
                      "rollouts of the same tasks."])
    elif padded_stats := data.get("variance" if value_only else "padded"):
        variance = padded_stats["variance"]
        lines.extend(["", "## Gradient variance", "",
                      "| Quantity | Estimate | 95% task bootstrap interval |", "| --- | ---: | ---: |"])
        labels = ("A", "V", "V_over_A", "G_star") + (("sample_task_mean_trace",) if value_only else ())
        for label in labels:
            result = variance[label]
            estimate = "—" if result["estimate"] is None else f'{result["estimate"]:.5g}'
            limits = "—" if result["ci95"] is None else ", ".join(f"{x:.5g}" for x in result["ci95"])
            lines.append(f"| {label} | {estimate} | {limits} |")
        lines.extend(["", f'Exact LoRA gradients. B2 uses the padded pass grouped by rollout, '
                      f'{variance["bootstrap_draws"]} problem resamples and c0/c1 = {variance["c0_over_c1"]}. '
                      f'G* is the continuous optimum with a lower bound of 1.'])
        if value_only:
            lines.append(f'The estimate of A subtracts V/{variance["rollouts_per_task"]} from the sample task-mean trace.')
    elif (outcome := data.get("b2_outcome")) and (run_data := data.get("variance_run")):
        exit_code = outcome["exit_code"]
        stopped = "timed out" if exit_code == 124 else f"exited {exit_code}"
        lines.extend(["", "## Gradient variance", "",
                      f'B2 saved {run_data["trajectories"]} sampled rollouts from {run_data["tasks"]} tasks. '
                      f'Padded replay reached {outcome["tasks_completed"]} task gradient summaries in memory '
                      f'and {stopped} before writing the variance result. '
                      'A, V, V/A, and G* are unavailable.'])
    if capability := data.get("output_only"):
        lines.extend(["", "## Output-only LoRA", "",
                      f'Installed vLLM {capability["vllm"]} does not support output-only activation. '
                      f'{capability["reason"]}'])
    lines.extend(["", f'Completed I8″ GPU lock time {data["lock_seconds"]:.0f} seconds.' if value_only else
                  f'Completed GPU lock time {data["lock_seconds"]:.0f} seconds.'])
    if value_only:
        total_seconds = data["lock_seconds"] + data["superseded_i8_lock_seconds"]
        lines.append(f'Total including the superseded I8 hold was {total_seconds:.0f} of the '
                     f'{data["stage_b_cap_seconds"]:,}-second Stage B cap.')
    lines.append("")
    write_json(out / "summary.json", data)
    write_json(report_data, {**previous, out.name: data})
    (ROOT / "REPLAY_REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "activation-support", "report"))
    parser.add_argument("--prime", action="store_true")
    parser.add_argument("--value-only", action="store_true")
    parser.add_argument("--replicated", action="store_true")
    args = parser.parse_args()
    options = {"prime": args.prime, "value_only": args.value_only}
    if args.action == "replay":
        run(**options, replicated=args.replicated)
    else:
        {"activation-support": activation_support, "report": report}[args.action](**options)


if __name__ == "__main__":
    guarded(main)
