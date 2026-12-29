"""Report the registered Amendment 26 measurements and their provenance."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import ours_a25_training_report as a25_report, ours_a26 as a26, ours_a26_train as training
from .information import Bootstrap
from .ours_a13_report import D1_HEADER, d1_row
from .ours_a22_report import CLASSES
from .ours_a23 import TRAIN_GOLD
from .ours_a24_report import check, status
from .ours_v3 import read, source
from .ours_v4_report import fmt
from .ours_v4_stage_a import ANNOTATION, annotations
from .runtime import ROOT, SEED, guarded, write_json
from .scoring import qa_normalize

CATEGORIES = ("Bridge-exact", "Final-hop exact", "Other posted", "Final answerer")
ZERO = 1e-3


def compress(bootstrap, observations):
    """Summarize paired observations with one shared problem resampling plan."""
    sums = np.zeros((len(bootstrap.problems), 3))
    index = {task: i for i, task in enumerate(bootstrap.problems)}
    for task, before, after in observations:
        sums[index[task]] += (1, before, after)
    total, before, after = sums.sum(axis=0)
    if not total:
        return {"count": 0, "A": None, "A_EC": None, "difference": None, "ci95": None}
    differences = sums[:, 2] - sums[:, 1]
    difference = differences[bootstrap.draws].sum(axis=1)
    count = sums[:, 0][bootstrap.draws].sum(axis=1)
    interval = np.quantile(difference[count > 0] / count[count > 0], (.025, .975)).tolist()
    return {"count": int(total), "A": float(before / total), "A_EC": float(after / total),
            "difference": float((after - before) / total), "ci95": interval}


def label(card, hops):
    value = qa_normalize(card["value"])
    for category, targets in ((CATEGORIES[0], hops[:-1]), (CATEGORIES[1], hops[-1:])):
        if any(card["paragraph"] == hop["paragraph"] and value in hop["aliases"] for hop in targets):
            return category
    return CATEGORIES[2]


def summarize(batches, gold):
    zero_rollout, bridge_zero = [], []
    credits = defaultdict(list)
    ps_all, ps_alias, ps_other = [], [], []
    w_distribution = Counter()
    exact_zero = 0
    indicator_diffs = []
    tasks = set()
    for rows, measured in batches:
        by_episode = defaultdict(list)
        for output in measured["outputs"]:
            by_episode[output["episode"]].append(output)
            indicator_diffs.append(abs(output["indicator"] - output["recorded"]))
        for row in rows:
            episode, task = row["episode"], row["problem"]
            tasks.add(task)
            rollout = measured["rollouts"][episode]
            w_distribution[rollout["woken"]] += 1
            for reader in rollout["readers"]:
                pair = task, float(reader["recorded_alias"]), reader["p"]
                ps_all.append(pair)
                (ps_alias if reader["recorded_alias"] else ps_other).append(pair)
            writes = a26.row_writes(row)
            final = {call["action"] for call in row["waves"][-1]["answerer_samples"]}
            output_a, output_ec = [], []
            for output in by_episode[episode]:
                before, after = output["recorded"], output["expected"]
                if output["reader"] is None:
                    if output["action"] in final:
                        credits[CATEGORIES[-1]].append((task, before, after))
                    continue
                output_a.append(abs(before))
                output_ec.append(abs(after))
                write = writes[output["wave"], output["reader"]]
                if not write["posted"]:
                    continue
                category = label(write["card"], gold[task])
                credits[category].append((task, before, after))
                if category == CATEGORIES[0]:
                    bridge_zero.append((task, abs(before) < ZERO, abs(after) < ZERO))
            zero_rollout.append((task, max(output_a, default=0.) < ZERO, max(output_ec, default=0.) < ZERO))
            exact_zero += max(output_a, default=0.) == 0
    bootstrap = Bootstrap.create(tasks)
    return {"zero_rollouts": compress(bootstrap, zero_rollout), "recorded_exact_zero_rollouts": exact_zero,
            "zero_bridges": compress(bootstrap, bridge_zero),
            "probabilities": {key: compress(bootstrap, obs) for key, obs in
                              (("All", ps_all), ("Recorded alias", ps_alias), ("Other recorded output", ps_other))},
            "mean_credit": {category: compress(bootstrap, credits[category]) for category in CATEGORIES},
            "W_distribution": dict(sorted(w_distribution.items())),
            "cap_bound": sum(count for size, count in w_distribution.items() if size > a26.READER_LIMIT),
            "indicator_difference": {"count": len(indicator_diffs),
                                     "mean": float(np.mean(indicator_diffs)), "max": max(indicator_diffs)}}


def prediction_checks(data):
    tests = {
        "Y1": {"Recorded zero-credit rollout share": check(data["zero_rollouts"]["A"], .525, .545),
               "Expected zero-credit rollout share": check(data["zero_rollouts"]["A_EC"], upper=.30)},
        "Y2": {"Expected zero-credit bridge share": check(data["zero_bridges"]["A_EC"], upper=.20)},
        "Y3": {"Absolute calibration gap": check(abs(data["probabilities"]["All"]["difference"]), upper=.05)},
        "Y4": {"Absolute bridge mean credit change": check(abs(data["mean_credit"]["Bridge-exact"]["difference"]),
                                                         upper=.05)},
        "Y5": {"Mean p_r for other recorded outputs": check(
            data["probabilities"]["Other recorded output"]["A_EC"], .02, .30)},
    }
    return {key: {"checks": metrics, "passed": status([row["passed"] for row in metrics.values()])}
            for key, metrics in tests.items()}


def gather():
    folders = [a26.OUT / "E5a" / f"update_{step}" for step in range(1, a26.UPDATES + 1)]
    paths = [folder / "summary.json" for folder in folders]
    updates = [read(path) for path in paths]
    batches = [(read(ROOT / update["rollout"]["path"])["rows"], read(ROOT / update["credit"]["path"]))
               for update in updates]
    ids = {row["problem"] for rows, _ in batches for row in rows}
    data = summarize(batches, dict(annotations(ids, path=TRAIN_GOLD)))
    assert data["zero_rollouts"]["count"] == 512
    score_paths = Counter(path for _, measured in batches for path in measured["scoring"].get("score_paths", ()))
    retries = {update["update"]: measured["scoring"]["eager_vllm_resumed_batches"]
               for update, (_, measured) in zip(updates, batches, strict=True)
               if measured["scoring"].get("eager_vllm_retry_batch") is not None}
    data.update(updates=updates, gpu_lock_seconds=a26.a25.hold_seconds("a26_e5a*.log"), bootstrap_seed=SEED,
                bootstrap_resamples=10000, w_empty_outputs=sum(update["w_empty_outputs"] for update in updates),
                w_empty_max_abs_difference=max(update["w_empty_max_abs_difference"] for update in updates),
                board_score_paths=dict(score_paths), board_scoring_retries=retries,
                inputs=[source(path) for path in (a26.AMENDMENT, TRAIN_GOLD, *paths,
                                                  *sorted((ROOT / "logs").glob("a26_e5a*.log")))],
                scripts=[source(Path(__file__)), *[source(ROOT / "code/swarm" / name) for name in (
                    "ours_a26.py", "ours_a25_train.py", "ours_a21.py", "ours_a21_response.py",
                    "ours_a12.py", "alias_scoring.py", "ours_v4.py")]])
    data["predictions"] = prediction_checks(data)
    return data


def difference(cell):
    low, high = cell["ci95"] or (None, None)
    return f'{fmt(cell["difference"])} [{fmt(low)}, {fmt(high)}]'


def render(data):
    lines = ["## Amendment 26", "", "### E5a. Expected-consequence credit on saved S-s2 rollouts", "",
             f'The eight saved updates supply {data["zero_rollouts"]["count"]} rollouts. Scoring used '
             f'{data["gpu_lock_seconds"]:,} GPU-lock seconds. The reader score is the teacher-forced probability '
             'of the exact VALUE sequence followed by the end-of-turn token, with the rollout adapter and '
             'the training model in inference mode. The recorded rollout uses '
             'temperature 0.7, top-p 1.0 and top-k disabled. Board scores use the existing synchronized scorer. '
             'The 95% intervals use 10,000 paired problem-cluster bootstrap resamples.', ""]
    if data["board_scoring_retries"]:
        retried = ", ".join(map(str, data["board_scoring_retries"]))
        score_paths = ", ".join(f'{path} ({count:,})' for path, count in data["board_score_paths"].items())
        lines.extend([f'CUDA illegal-memory accesses required restarting board scoring in updates {retried}. '
                      f'Completed board-scoring queries by path were {score_paths}.', ""])
    lines += [
             "| Measure | Count | Recorded A | Expected A | Difference [95% CI] |",
             "| --- | ---: | ---: | ---: | ---: |"]
    entries = [("Rollouts with all reader |credit| < 0.001", data["zero_rollouts"]),
               ("Bridge-exact cards with |credit| < 0.001", data["zero_bridges"]),
               *((f"Mean credit for {category.lower()}", metric)
                 for category, metric in data["mean_credit"].items())]
    for name, metric in entries:
        lines.append(f'| {name.replace("|", "&#124;")} | {metric["count"]:,} | {fmt(metric["A"])} | '
                     f'{fmt(metric["A_EC"])} | {difference(metric)} |')
    lines.extend(["", f'{data["recorded_exact_zero_rollouts"]} of {data["zero_rollouts"]["count"]} rollouts '
                  "have recorded reader credits that are all exactly zero. Y1 uses the registered "
                  "near-zero cutoff of 0.001 for both columns.", "",
                  "| Answer-capable woken readers | Count | Recorded alias share | Mean p_r | Difference [95% CI] |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for name, metric in data["probabilities"].items():
        lines.append(f'| {name} | {metric["count"]:,} | {fmt(metric["A"])} | '
                     f'{fmt(metric["A_EC"])} | {difference(metric)} |')
    distribution = ", ".join(f'{size} → {count}' for size, count in data["W_distribution"].items())
    lines.extend(["", f'Rollout counts by answer-capable woken readers are {distribution}. '
                  f'The cap of three binds in {data["cap_bound"]} rollouts.', "",
                  f'The W-empty check covered {data["w_empty_outputs"]:,} outputs. Its maximum absolute '
                  f'difference was {data["w_empty_max_abs_difference"]:.6g}. For recorded-indicator probabilities, '
                  f'the mean and maximum absolute differences across {data["indicator_difference"]["count"]:,} '
                  f'outputs were {data["indicator_difference"]["mean"]:.6g} and '
                  f'{data["indicator_difference"]["max"]:.6g}. The indicator check retains the measured cap '
                  'selection and its highest-probability aliases.', "",
                  "| Prediction | Measure | Observed | Decision |", "| --- | --- | ---: | --- |"])
    for key, prediction in data["predictions"].items():
        decision = "passed" if prediction["passed"] else "failed"
        for name, metric in prediction["checks"].items():
            lines.append(f'| {key} | {name} | {fmt(metric["observed"])} | {decision} |')
    return "\n".join(lines) + "\n"


def gather_training():
    dest = training.OUT / training.ARM
    updates = {}
    for step in range(1, a26.UPDATES + 1):
        path = dest / f"update_{step}/summary.json"
        if path.is_file():
            updates[step] = {**read(path), "source": source(path)}
    if not updates:
        return None

    a25 = a26.a25
    splits = {"dev50": a25.stage_d.problems(), "H300": a25.h300()}
    gold = dict(annotations({item.id for items in splits.values() for item in items}))
    evaluations = {}
    for split, items in splits.items():
        aliases = a25_report.held_aliases(items, gold)
        for step in a25.EVALUATIONS:
            for mode in a25.MODES:
                folder = dest / f"evaluation_{step}" / split / mode
                if (folder / "summary.json").is_file():
                    evaluations[f"S-EC u{step} {split} {mode}"] = a25_report.readout(folder, items, gold, aliases)
    logs = sorted((ROOT / "logs").glob(training.LINK_LOGS))
    return {"updates": updates, "evaluations": evaluations, "completed": training.completed(),
            "gpu_lock_seconds": a25.hold_seconds(training.LINK_LOGS), "cap_seconds": training.CAP_SECONDS,
            "inputs": [source(path) for path in (training.PREDICTIONS, ANNOTATION, a25.stage_d.PLAN, *logs)],
            "scripts": [source(Path(__file__)), *[source(ROOT / "code/swarm" / name) for name in (
                "ours_a26_train.py", "ours_a26.py", "ours_a22.py", "ours_a25_train.py",
                "ours_a25_training_report.py")]]}


def render_training(data):
    steps = sum(len(update["optimizer_steps"]) for update in data["updates"].values())
    lines = ["### E5b. S-EC training", "",
             f'S-EC completed {len(data["updates"])} updates and {steps} optimizer steps in '
             f'{data["gpu_lock_seconds"]:,} of {data["cap_seconds"]:,} GPU-lock seconds.', "", *D1_HEADER]
    lines.extend(d1_row(label, row["summary"]) for label, row in data["evaluations"].items())
    lines.extend(["", "| Readout | P(L1) count | Wave-1 holder exact share | Woken-holder exact share | "
                  "Exact | Sentence | Echo | Other | NONE |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for label, row in data["evaluations"].items():
        counts = " | ".join(str(row["classes"][name]) for name in CLASSES)
        lines.append(f'| {label} | {row["first_last"]} | {fmt(row["wave1_holder_exact_share"])} | '
                     f'{fmt(row["woken_exact_share"])} | {counts} |')
    return "\n".join(lines) + "\n"


def main():
    data = gather()
    write_json(a26.OUT / "E5a/summary.json", data)
    machine = ROOT / "results/report_data.json"
    previous = read(machine)
    amendment = {"E5a": data}
    section = render(data)
    if trained := gather_training():
        amendment["E5b"] = trained
        section += "\n" + render_training(trained)
    previous["train_a13"]["amendment_26"] = amendment
    write_json(machine, previous)
    report = ROOT / "TRAIN_A13_REPORT.md"
    original = report.read_text().partition("\n## Amendment 26\n")[0].rstrip()
    report.write_text(f"{original}\n\n{section}")


if __name__ == "__main__":
    guarded(main)
