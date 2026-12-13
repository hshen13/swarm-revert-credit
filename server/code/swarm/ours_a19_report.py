"""Render the published baseline comparison from saved development rows."""

from . import ours_a68_report as a68_report
from .information import Bootstrap
from .ours_a13 import row_file
from .ours_a13_report import count, response_quality
from .ours_a19_train import CAP, DRMAS_RERUN, EVALUATIONS, OUT, QWEN, stage_d
from .ours_a20 import OUT as LATENT_OUT
from .ours_a22 import AMENDMENT as A22, OUT as A22_OUT, STEPS as A22_STEPS
from .ours_a24 import AMENDMENT as A24, ARMS as A24_ARMS, OUT as A24_OUT, STEPS as A24_STEPS
from .ours_a25_cpu import SEED as X1_SEED
from .ours_a33 import OUT as A33
from .ours_v3 import read, source
from .ours_v4_report import fmt, fraction, interval, proportion, scores
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds

DEVIATIONS = {
    "BL-MAGRPO": "Shared policy and four aligned trajectories replace the paper's task-specific recursive joint tree.",
    "BL-MAGRPO-8": "Amendment 22 applies the BL-MAGRPO joint advantage with token-ratio clipping and eight optimizer steps per update.",
    "BL-C3": "I8⁗ counterfactual continuations replace the fixed two-agent tree.",
    "BL-DrMAS": "The original mapping counted content rejections and format failures as invalid. Four trajectories replace five.",
    "BL-ATGRPO": "I8⁗ selects one path at training time and uses ordinary ungated sampling at evaluation.",
    "BL-LEAD": "The rubric judges reader cards from the pre-wave board and private evidence using the frozen base.",
    "BL-SHARP": "The card validator provides the process signal. Worker masking follows the I8⁗ frontier.",
    "BL-CCPO": "Use per-reader margins and a solo final answerer on an empty board.",
    "BL-COSAC": "Use normalized open-answer bins and one joint adapter update.",
    "BL-MaxRL": "Use four trajectories and the resulting compute index of three.",
    "L (MaxRL variant)": "Use teacher-forced alias likelihood with the exact final-step expectation (A20, A60).",
    "BL-1GRPO": "Use the full-evidence one-agent runtime and four completions per task.",
    "BL-MAPPO": "Use a centralized value head on the shared adapter with question and pre-wave board as state.",
    DRMAS_RERUN: "Under A61, reader penalties apply only to format failures. Four trajectories replace five.",
}
HELD_A62 = {"BL-SHARP", "BL-CCPO", "BL-COSAC", "BL-MaxRL", "BL-1GRPO", "BL-MAPPO", DRMAS_RERUN}


def evaluation_quality(rows):
    if "waves" in rows[0]:
        return response_quality(rows)
    return {
        "reader_cuts": None,
        "answerer_cuts": fraction(sum(row["call"]["finish"] == "length" for row in rows), len(rows)),
        "unparsable_answers": fraction(sum(not row["parsable"] for row in rows), len(rows)),
    }


def gather():
    inputs = {}

    def load(path):
        if path.is_file():
            entry = source(path)
            inputs[entry["path"]] = entry["sha256"]
            return read(path)
        return None

    items = stage_d.problems()
    bootstrap = Bootstrap.create(item.id for item in items)
    x1_bootstrap = Bootstrap.create((item.id for item in items), seed=X1_SEED)
    x1 = A33 / "X1"
    x1_plan = load(x1 / "plan.json")
    x1_evaluations = {(entry["label"], entry["step"]): x1 / f"checkpoint_{index:02}/dev50"
                      for index, entry in enumerate(x1_plan["checkpoints"], 1) if "dev50" in entry["splits"]} if x1_plan else {}

    def comparison_rows(folder):
        if not (folder / "summary.json").is_file():
            return None
        return {item.id: load(row_file(folder, item)) for item in items}

    refs = {
        "F u8": comparison_rows(ROOT / "results/train_a18" / QWEN / "F/evaluation_8/ungated"),
        "D0′ (a′)": comparison_rows(ROOT / "results/train_a15" / QWEN / "D0/a"),
    }
    arms = {}
    a24_started = any((ROOT / "queue").glob("train_a24_*.done"))
    variants = [(arm, arm, 22 if arm == "BL-MAGRPO-8" else 19) for arm in DEVIATIONS]
    if a24_started:
        variants.extend((f"{arm} (A24)" if arm == card else arm, arm, 24) for arm, card in A24_ARMS.items())
    for label, arm, amendment in variants:
        latent = arm == "L (MaxRL variant)"
        equal_steps = amendment in (22, 24)
        if amendment == 22 and not any((ROOT / "logs").glob(f"train_a22_{QWEN}_{arm}_link*.log")):
            continue
        method = A24_ARMS[arm] if amendment == 24 else arm
        card_arm = "BL-DrMAS" if method == DRMAS_RERUN else method
        card = source(A22 if amendment == 22 else ROOT / ("amend/AMENDMENT_20_board_as_latent_likelihood.md" if latent
                                                         else f"baselines/CARD_{card_arm}.md"))
        inputs[card["path"]] = card["sha256"]
        if amendment == 19 and arm in HELD_A62:
            arms[label] = {"last_update": 0, "evaluations": {}, "gpu_lock_seconds": 0,
                           "training_gpu_seconds": 0, "optimizer_steps_per_update": 1,
                           "optimizer_steps_total": 0, "held": True,
                           "card": card["path"], "deviation": DEVIATIONS[arm]}
            continue
        folder = LATENT_OUT / "L" if latent else {19: OUT, 22: A22_OUT, 24: A24_OUT}[amendment] / arm
        done = ROOT / "queue" / f"train_a24_{arm}.done"
        if amendment == 24 and done.is_file():
            done_entry = source(done)
            inputs[done_entry["path"]] = done_entry["sha256"]
        updates = {step: row for step in range(1, max(EVALUATIONS) + 1)
                   if (row := load(folder / f"update_{step}/summary.json")) is not None}
        for row in updates.values():
            inputs[row["rollout"]["path"]] = row["rollout"]["sha256"]
        pattern = f"train_a20_{QWEN}_L_link*.log" if latent else f"train_a{amendment}_{QWEN}_{arm}_link*.log"
        holds = list(gpu_holds(ROOT / "logs", pattern))
        for log, _, _ in holds:
            saved = source(log)
            inputs[saved["path"]] = saved["sha256"]
        evaluations = {}
        evaluation_paths = {step: folder / f"evaluation_{step}/ungated" for step in EVALUATIONS}
        if amendment == 24:
            evaluation_paths.update((step, path) for (name, step), path in x1_evaluations.items()
                                    if name == arm and (path / "a25_summary.json").is_file())
        for step, evaluation in evaluation_paths.items():
            summary = load(evaluation / "summary.json")
            if summary is None:
                continue
            rows = [load(row_file(evaluation, item)) for item in items]
            audit = summary.get("audit")
            from_x1 = evaluation == x1_evaluations.get((arm, step))
            paired_bootstrap = x1_bootstrap if from_x1 else bootstrap
            evaluations[step] = {"accuracy": scores(rows, bootstrap), "mean_task_seconds": summary["timing"]["task"]["mean"],
                                 "quality": evaluation_quality(rows),
                                 "training_gpu_seconds": sum(row["training_gpu_seconds"] for key, row in updates.items()
                                                             if key <= step),
                                 "paired": {name: scores(rows, paired_bootstrap, ref) for name, ref in refs.items() if ref},
                                 "evaluation_part": "X1" if from_x1 else None,
                                 "relay": {"p_last": audit["last_on_board"], "q_last": audit["last_on_board_em"]["true"],
                                           "fill": summary["stage_d_metrics"]["relay_fill"]} if audit else None}
        steps = {step: len((row["optimizer_step"] if amendment == 24 else row)["optimizer_steps"])
                 if equal_steps else 1 for step, row in updates.items()}
        deviation = DEVIATIONS[method]
        if amendment == 24:
            deviation += " Amendment 24 uses eight task-split optimizer steps with pre-update token-ratio clipping."
            if arm == "BL-COSAC":
                deviation += " A67 retains COSAC's dual clip at 3 for negative advantages."
            if arm == "BL-C3-8" and done.is_file():
                deviation += (" Link 2 hit CUDA out of memory during update 2 because an outside job held GPU "
                              "memory ([A69](ANSWERS.md#a69-q41-the-22-gib-allocation-is-a-live-job-not-a-stale-one-2026-12-03t0220z)). "
                              "One update completed before the Amendment 24 run closed. Amendment 33 X1 evaluated the saved adapter.")
            if arm == "BL-ATGRPO-8":
                interruption = done.with_suffix(".link1-shell-error")
                if interruption.is_file():
                    entry = source(interruption)
                    inputs[entry["path"]] = entry["sha256"]
                    deviation += (" Link 1 saved update 1 while the outside allocation was active. "
                                  "A shell parse error after the GPU workload interrupted the handoff. "
                                  "The continuation uses the saved checkpoint and the remaining GPU-lock budget.")
        arms[label] = {"last_update": max(updates, default=0), "evaluations": evaluations,
                       "optimizer_steps_per_update": {19: 1, 22: A22_STEPS, 24: A24_STEPS}[amendment],
                       "optimizer_steps_total": sum(steps.values()), "held": False,
                       "gpu_lock_seconds": sum(int((stop - start).total_seconds()) + 1 for _, start, stop in holds),
                       "training_gpu_seconds": sum(row["training_gpu_seconds"] for row in updates.values()),
                       "card": card["path"], "deviation": deviation,
                       "amendment": amendment, "closed": amendment == 24 and done.is_file()}
    scripts = [source(ROOT / "code/swarm" / path) for path in
               ("ours_a19_report.py", "ours_a19_train.py", "ours_a19_credit.py", "ours_a19_c3.py",
                "ours_a19_atgrpo.py", "ours_a19_lead.py", "ours_a19_ablation.py", "ours_a19_cosac.py",
                "ours_a19_mappo.py", "ours_a12.py", "ours_v3_credit_train.py", "ours_a13_relay.py", "ours_a13.py",
                "ours_v4_report.py", "ours_a20.py", "alias_scoring.py", "ours_a13_report.py")]
    if "BL-MAGRPO-8" in arms:
        scripts.append(source(ROOT / "code/swarm/ours_a22.py"))
    if a24_started:
        entry = source(A24)
        inputs[entry["path"]] = entry["sha256"]
        scripts.extend(source(ROOT / path) for path in ("code/swarm/ours_a24.py", "code/swarm/training.py",
                                                       "queue/train_a24.sh", "queue/wait_gpu_a69.sh"))
    data = {"arms": arms, "reference_available": {name: ref is not None for name, ref in refs.items()},
            "cap_gpu_seconds": CAP, "inputs": inputs, "amendment_24_started": a24_started,
            "scripts": {entry["path"]: entry["sha256"] for entry in scripts}}
    if timing := a68_report.gather(inputs, data["scripts"]):
        data["common_session_timing"] = timing
    return data


def render(data):
    common_timing = data.get("common_session_timing")
    equal_steps = ("Amendment 24 also uses eight steps per update. A19 rows skipped under A62 are historical. "
                   "The interrupted BL-SHARP link is excluded from the A24 restart."
                   if data.get("amendment_24_started") else
                   "A62 holds the remaining arms and excludes the interrupted BL-SHARP link.")
    lines = ["# Amendment 19 — published baseline methods", "",
             "Metrics use the same 50 development tasks and paired 95% problem-cluster bootstrap intervals. "
             "Training GPU seconds are cumulative through the update shown. "
             f"Each arm has a cap of {data['cap_gpu_seconds']:,} GPU-lock seconds. The lock column counts closed holds. "
             "Amendment 19 uses 1 optimizer step per update (8 in total for a full run). "
             "Amendment 22 BL-MAGRPO-8 uses 8 optimizer steps per update (64 in total for a full run). "
             "The table shows cumulative steps through the displayed update. " + equal_steps, ""]
    if common_timing:
        lines += ["Cross-arm speed comparisons use the common-session timing table. The original task times "
                  "remain in the evaluation table for the run history.", ""]
    if any(row.get("evaluation_part") == "X1" for entry in data["arms"].values()
           for row in entry["evaluations"].values()):
        lines += ["The COSAC and C3 partial checkpoints were evaluated on dev50 in Amendment 33 X1. Their paired "
                  "differences against D0′ (a′) use 10,000 resamples with seed 20261207.", ""]
    lines += [
             "| Arm | Update | Optimizer steps per update / total | EM | F1 | Mean task s | Training GPU s | GPU-lock s | P(L) | q_L | Relay fill |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    comparisons = ["", "| Arm | Update | ΔEM vs F u8 | ΔF1 vs F u8 | ΔEM vs D0′ (a′) | ΔF1 vs D0′ (a′) |",
                   "| --- | ---: | ---: | ---: | ---: | ---: |"]
    quality_rows = ["", "| Arm | Update | Reader cap cuts | Answerer cap cuts | Unparsable answers |",
                    "| --- | ---: | ---: | ---: | ---: |"]
    for arm_id, entry in data["arms"].items():
        arm = "BL-DrMAS (content-rejection penalties)" if arm_id == "BL-DrMAS" else arm_id
        last_update = entry["last_update"]
        steps = entry["optimizer_steps_per_update"]
        if entry["held"]:
            state = "A19 unrun (A62)" if data.get("amendment_24_started") else "Held (A62)"
            lines.append(f"| {arm} | {state} | {steps} / — | — | — | — | — | — | — | — | — |")
            continue
        lock_seconds = f'{entry["gpu_lock_seconds"]:,}' if entry["gpu_lock_seconds"] else "—"
        evaluations = {int(step): row for step, row in entry["evaluations"].items()}
        for step, row in evaluations.items():
            relay = row["relay"]
            update = f"After {step} {'update' if step == 1 else 'updates'}" if row.get("evaluation_part") == "X1" else str(step)
            cells = [arm, update, f"{steps} / {step * steps}",
                     *(interval(row["accuracy"][metric]) for metric in ("em", "f1")),
                     fmt(row["mean_task_seconds"]), fmt(row["training_gpu_seconds"]),
                     lock_seconds if step == last_update else "—",
                     *(count(relay[key]) if relay else "—" for key in ("p_last", "q_last", "fill"))]
            lines.append("| " + " | ".join(cells) + " |")
            paired = [interval(row["paired"][ref][metric]) if ref in row["paired"] else "—"
                      for ref in ("F u8", "D0′ (a′)") for metric in ("em", "f1")]
            comparisons.append(f"| {arm} | {update} | " + " | ".join(paired) + " |")
            quality = [proportion(cell) if cell else "—" for cell in row["quality"].values()]
            quality_rows.append(f"| {arm} | {step} | " + " | ".join(quality) + " |")
        if last_update not in evaluations:
            training = fmt(entry["training_gpu_seconds"]) if last_update else "—"
            status = last_update or ("Closed without evaluation" if entry.get("closed") else "Pending")
            lines.append(f'| {arm} | {status} | {steps} / {entry["optimizer_steps_total"]} | '
                         f'— | — | — | {training} | {lock_seconds} | — | — | — |')
    if len(comparisons) > 3:
        lines.extend(comparisons)
    if not data["reference_available"]["F u8"]:
        lines.extend(["", "Arm F stopped during update 2. Its update-8 paired comparison is unavailable."])
    if len(quality_rows) > 3:
        lines.extend(quality_rows)
    if common_timing:
        lines.extend(a68_report.render(common_timing))
    lines.extend(["", "## Deviations", "", "| Arm | Stage D mapping |", "| --- | --- |"])
    lines.extend(f'| [{arm}]({entry["card"]}) | {entry["deviation"]} |' for arm, entry in data["arms"].items())
    return "\n".join(lines) + "\n"


def main():
    data = gather()
    path = ROOT / "results/report_data.json"
    write_json(path, {**read(path), "train_a19": data})
    (ROOT / "BASELINES_REPORT.md").write_text(render(data))


if __name__ == "__main__":
    guarded(main)
