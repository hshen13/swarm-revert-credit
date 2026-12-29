"""Render the measured Amendment 12 runs and the registered endpoint."""

from .ours_a12 import ARMS
from .ours_a42 import OUT as ADAPTER_CHECK
from .ours_v3 import read, source
from .ours_v4_report import fmt
from .ours_v4_train_report import gather, render
from .runtime import ROOT, guarded, write_json

OUT = ROOT / "results/train_a12"
RESTART = ROOT / "results/train_a12_restart"
QWEN = "qwen35_9b"


def adapter_audit(data):
    checks = {}
    for base in ARMS:
        path = ADAPTER_CHECK / base / "summary.json"
        if path.is_file():
            check = read(path)
            checks[base] = check
            for entry in [source(path), source(path.with_name("scores.json")), check["checkpoint"],
                          *check.get("rollouts", [check["rollout"]] if "rollout" in check else [])]:
                data["inputs"][entry["path"]] = entry["sha256"]
            if exported := check.get("fixed_adapter"):
                data["inputs"][exported["path"]] = exported["sha256"]
    if not checks:
        return []
    data["adapter_checks"] = checks
    data["scripts"].append(source(ROOT / "code/swarm/ours_a42.py"))
    lines = ["## A42 serving verification", "",
             "The check teacher-forces each saved completion token at temperature 1. "
             "A and B use the same vLLM engine. C is unpadded Transformers replay with the PEFT adapter.",
             "",
             "| Base | Comparison | Requests | Tokens | Mean absolute delta | P99 | Maximum |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    comparisons = (("a_vs_b", "A vs B, original adapter"), ("b_vs_c", "B vs C, original adapter"),
                   ("a_vs_c", "A vs C"), ("a_vs_fixed_b", "A vs B, serving export"),
                   ("fixed_b_vs_c", "B vs C, serving export"))
    for base, check in checks.items():
        for key, label in comparisons:
            if row := check.get(key):
                lines.append(f'| {base} | {label} | {check["reader_requests"]} | {row["tokens"]} | '
                             f'{row["mean"]:.6f} | {row["p99"]:.6f} | {row["max"]:.6f} |')
    for base, check in checks.items():
        original = check["as_passed_slots"]["nonzero_modules"]
        lines.append(f'\n{base} vLLM applied nonzero LoRA weights in {original} modules with the original adapter.')
        if fixed := check.get("fixed_slots"):
            lines.append(f'The serving export applied nonzero weights in {fixed["nonzero_modules"]} modules.')
        decision = "passed" if check["passed"] else "failed"
        lines.append(f'The serving check {decision} the {check["gate_limit"]:.2f} nats per token mean gate.')
        if check.get("synthetic_adapter"):
            lines.append("The Gemma check uses a seeded nonzero LoRA fixture because Gemma has no trained checkpoint.")

    if checks.get(QWEN, {}).get("as_passed_no_op"):
        runs = [
            ("Amendment 12 before A42", "O sampled updates 2 and 3 and evaluated update 2 via resident LoRA requests.",
             ["results/train_a12/qwen35_9b/O/update_3/rollout.json", "logs/train_a12_qwen35_9b_O_link1.log"],
             "resident"),
            ("Old I8″ Stage C", "O, GT, SF, MC and MX sampled updates 2–4 and evaluated update 4. "
             "1A sampled updates 2–3.",
             [f"logs/train_v4pp_qwen35_9b_{arm}_{step}.log"
              for arm, step in (("O", 4), ("GT", 4), ("SF", 4), ("MC", 4), ("MX", 4), ("1A", 3))],
             "startup"),
            ("Amendment 10 Stage B", "C1 and C0 evaluated update 1.",
             [f"logs/credit_v3_qwen35_9b_{arm}.log" for arm in ("C1", "C0")], "startup"),
            ("Amendment 07 S5", "T1, T2 and T4 sampled update 2 and evaluated on the 16-item slice.",
             [f"logs/smoke_v2_qwen35_9b_{task}_train_2.log" for task in ("T1", "T2", "T4")], "startup"),
            ("A28 S5 replay diagnostic", "T1 update 2 cold and warm vLLM checks submitted the update-1 adapter.",
             ["results/smoke_v2/training/replay/T1_cache_update_2.json", "logs/smoke_v2_replay_qwen35_9b.log"],
             "startup"),
            ("Stage 0 S-D", "R1 and R2 sampled update 2. R2 also evaluated its saved adapter.",
             [f"logs/smoke_train_qwen35_9b_{arm}.log" for arm in ("R1", "R2")], "startup"),
        ]
        lines.extend(["", "### Earlier Qwen vLLM runs", "",
                      "These runs submitted the same unmodified text-only PEFT key prefix to the same vLLM "
                      "conditional architecture. The original path left the trained adapter inactive. "
                      "The trainers still produced and used the saved PEFT weights in Transformers.", "",
                      "| Run | Affected requests | How vLLM got the checkpoint |",
                      "| --- | --- | --- |"])
        data["earlier_lora_runs"] = []
        for run, affected, paths, mode in runs:
            entries = [source(ROOT / path) for path in paths]
            data["inputs"].update({entry["path"]: entry["sha256"] for entry in entries})
            data["earlier_lora_runs"].append({"run": run, "affected": affected, "loader": mode, "inputs": entries})
            path_label = "Resident engine, per-update request" if mode == "resident" else "Engine startup, same request loader"
            lines.append(f"| {run} | {affected} | {path_label} |")
    return lines


def details(data):
    lines = [
        "## Amendment 12 replay and optimizer",
        "",
        "Each update uses two passes over four task minibatches. All arms use the same clipped "
        "surrogate with old log-probabilities recomputed by the training model before the first step. "
        "The sampled-versus-replayed differences are measured separately.",
        "",
        "The padding check uses 64 sampled reader outputs from the first O batch. Pilot O and GT "
        "updates count toward the equal schedule. Model and vLLM engine stay resident within each "
        "GPU link, with checkpoint reloads across links. Each adapter version has a distinct vLLM request ID.",
        "",
        "The policy-change readout uses the shared update-0 records. The runner recovers token IDs by "
        "replaying the saved requests with their original seeds and matching the decoded text and token "
        "count. Where that replay differs, it re-encodes the original visible text. A length difference "
        "can include an unrecorded stop token. The 1A readout uses its default one-agent completions. "
        "The update-0 change is zero by definition.",
    ]
    for base, result in data["bases"].items():
        lines.extend(["", f"### {base}"])
        if padding := result["padding"]:
            lines.extend(["", "| Padding | Outputs | Tokens | Mean abs. difference | P99 | Maximum |",
                          "| --- | ---: | ---: | ---: | ---: | ---: |"])
            for mode in ("left", "right"):
                if row := padding[mode]:
                    lines.append(f'| {mode} | {padding["outputs"]} | {row["tokens"]} | {row["mean"]:.6f} '
                                 f'| {row["p99"]:.6f} | {row["max"]:.6f} |')
            decision = "passed" if padding["passed"] else "failed"
            lines.append(f'\nThe {padding["selected"]} replay {decision} the {padding["limit"]:.2f} '
                         "nats per token mean-absolute-difference gate.")
        if schedule := result["schedule"]:
            u = schedule["updates"]
            if u:
                lines.append(f'\nThe projection selects {u} updates per arm '
                             f'({u * schedule["optimizer_steps_per_update"]} optimizer steps), '
                             f'with {schedule["projected_total_seconds"][str(u)]:.0f} projected seconds '
                             f'of {schedule["budget_seconds"]} available.')
                if u % 4:
                    lines.append("The registered sampling counts give the arms the same task set in "
                                 "each complete four-update block. The last partial block covers additional "
                                 "tasks in O because O samples 64 distinct tasks per update and the other "
                                 "arms sample 16.")
            else:
                lines.append("\nThe smallest equal even schedule exceeds the projected cap.")
        lines.extend(["", "| Arm | Update | Steps | Sampling s | Old log-probability and norms s | Steps s | Eval s | vLLM vs replay mean | P99 | Max |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for arm, arm_data in result["arms"].items():
            for step, row in sorted(arm_data["updates"].items()):
                delta = row["sample_replay"]
                evaluation = arm_data["timing"].get(step, {}).get("gpu_seconds")
                times = [fmt(row[key]) for key in ("sampling_seconds", "old_logprob_seconds", "steps_seconds")]
                lines.append(f'| {arm} | {step} | {len(row["optimizer_steps"])} | ' + " | ".join(times) +
                             f' | {fmt(evaluation)} | {delta["mean"]:.5f} | {delta["p99"]:.5f} | {delta["max"]:.5f} |')
        lines.extend(["", "| Arm | Update | Fixed update-0 outputs | Tokens | Mean abs. policy change | Reconstructed | Length differences |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for arm, arm_data in result["arms"].items():
            for step, row in sorted(arm_data["policy_change"].items()):
                lines.append(f'| {arm} | {step} | {row["outputs"]} | {row["tokens"]} '
                             f'| {row["mean"]:.6f} | {row["reconstructed_outputs"]} | {row["encoded_length_differs"]} |')
    return "\n".join(lines) + "\n"


def main():
    data = gather(out=OUT, arm_order=ARMS, amendment_12=True)
    audit = adapter_audit(data)
    old_text = ""
    old_check = data.get("adapter_checks", {}).get(QWEN, {})
    if old_check.get("as_passed_no_op"):
        old_qwen = {**data, "bases": {QWEN: data["bases"][QWEN]}}
        data["pre_a42_qwen"] = data["bases"][QWEN]
        restart = gather(out=RESTART, arm_order=ARMS, amendment_12=True)
        data["bases"][QWEN] = restart["bases"][QWEN]
        data["inputs"].update(restart["inputs"])
        old_text = ("\n## Qwen before A42\n\n"
                    "The vLLM rollouts and evaluations below ran without an effective trained adapter. "
                    "Their optimizer steps and replay statistics are preserved. The restart has a fresh GPU-hour cap.\n\n"
                    + render(old_qwen, amendment_12=True).split("\n", 1)[1]
                    + "\n" + details(old_qwen))
    path = ROOT / "results/report_data.json"
    prior = read(path)
    write_json(OUT / "summary.json", data)
    write_json(path, {**prior, OUT.name: data})
    (ROOT / "TRAIN_A12_REPORT.md").write_text(
        render(data, amendment_12=True) + "\n" + details(data)
        + ("\n" + "\n".join(audit) + "\n" if audit else "") + old_text)


if __name__ == "__main__":
    guarded(main)
