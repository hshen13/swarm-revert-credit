"""Run a resumable GPU hold for the OAI-Math references and Amendment 31."""

import argparse
from os import getloadavg
from subprocess import check_output
from time import monotonic

from .engine import Engine
from .episodes import Settings, run
from .ours_a31 import (
    CHEAP, CONTEXT, LONG, REPAIRED_ITEMS, REPAIRED_LABELS, REPAIRED_RESULTS, RESULTS as BEFORE_RESULTS,
    SHORT, SW, T2_SETTINGS, VOTE, decode_rate,
    annotate_calls, calibrate, items, references, score_item, swarm, validation_blocks,
)
from .ours_v3 import read, source
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds

CAPS = {"cheap": 14 * 3600, "H1": 60 * 3600}
LINK = 7160
RESERVE = 45
RESULTS = REPAIRED_RESULTS
CALIBRATION = RESULTS / "calibration.json"
BEFORE_CALIBRATION = BEFORE_RESULTS / "calibration.json"
REPAIR_STOP = ROOT / "queue/a31_a32.stop"


def before_seconds(part):
    return sum(int((stop - start).total_seconds()) + 1
               for _, start, stop in gpu_holds(ROOT / "logs", f"a31_{part}_link*.log"))


def repaired_seconds(part):
    return sum(int((stop - start).total_seconds()) + 1
               for _, start, stop in gpu_holds(ROOT / "logs", f"a31_a32_{part}_link*.log"))


def used_seconds(part):
    return before_seconds(part) + repaired_seconds(part)


def repaired_items(split):
    return items(split, directory=REPAIRED_ITEMS)


def changed_items(split):
    original = {item.task.id: item for item in items(split)}
    return [item for item in repaired_items(split) if original[item.task.id] != item]


def reusable_calibration(training):
    if not BEFORE_CALIBRATION.is_file():
        return None
    original_first = items("train")[0]
    calibration = read(BEFORE_CALIBRATION)
    if training[0] == original_first and calibration["problem"] == original_first.task.id:
        return {**calibration, "reused_from": source(BEFORE_CALIBRATION)}
    return None


def remaining(part):
    return max(0, CAPS[part] - used_seconds(part) - 16) if part in CAPS else LINK


def rows_path(part, arm, item):
    return RESULTS / part / arm / item.task.id


def metrics_path(part, arm, item):
    return rows_path(part, arm, item) / "metrics.json"


def save_result(part, arm, item, row):
    folder = rows_path(part, arm, item)
    calls = folder / "calls.json"
    stages = row.pop("stages")
    write_json(calls, stages)
    row["calls_source"] = source(calls)
    row["inference_stack"] = stages[0][0]["inference_stack"]
    row["split"] = item.split
    write_json(metrics_path(part, arm, item), row)
    print(part, arm, item.task.id, row["correct"], round(row["wall_seconds"], 3), flush=True)


def groups(arm, rows, width):
    return [(arm, rows[index:index + width]) for index in range(0, len(rows), width)]


def long_groups(rows, include_vote=True):
    posts = []
    for index, item in enumerate(rows):
        arms = (SW, VOTE) if index % 2 == 0 else (VOTE, SW)
        posts.extend((arm, [item]) for arm in arms if include_vote or arm == SW)
    return posts + groups(LONG, rows, 2) + groups(SHORT, rows, 4)


def cheap_references(engine, batch, arm, settings):
    selected = Settings(arm, post_cap=settings["post_cap"], think_cap=settings["think_cap"],
                        final_cap=settings["single_final_cap"] if arm == "I0" else settings["final_cap"])
    episodes = run(engine, [item.task for item in batch], selected)
    rows = []
    for item, episode in zip(batch, episodes, strict=True):
        calls = annotate_calls(engine, [None] * len(episode.calls), episode.calls)
        stages = ([calls[start:start + selected.agents]
                   for start in range(0, selected.agents * selected.rounds, selected.agents)]
                  if arm == "I5" else [])
        stages.append(calls[-1:])
        rows.append(score_item(item, arm, stages))
    return rows


def missing(part, sequence):
    for arm, batch in sequence:
        pending = [item for item in batch if not metrics_path(part, arm, item).is_file()]
        if pending:
            yield arm, pending


def estimated_seconds(part, arm, batch):
    # Time estimates keep whole episodes out of the last minutes of each link.
    history = sorted((RESULTS / part / arm).glob("*/metrics.json"), key=lambda path: path.stat().st_mtime)
    recent = [read(path) for path in history[-5:]]
    if recent:
        measured = 1.2 * max(row["wall_seconds"] + row["checker_seconds"] for row in recent)
        # An early-finishing swarm item can underestimate a full four-round episode.
        return max(2200, measured) if arm == SW else measured
    return 240 if part == "cheap" or arm == SHORT else 2200 if len(batch) == 1 else 4000


def run_groups(part, sequence, engine, stop, caps, settings):
    for arm, batch in missing(part, sequence):
        if part in ("H1", "H2") and REPAIR_STOP.exists():
            return False
        if part == "H2" and (ROOT / "queue/a31_h2.stop").exists():
            return False
        if monotonic() + estimated_seconds(part, arm, batch) + RESERVE > stop:
            return False
        if part == "cheap":
            rows = cheap_references(engine, batch, arm, settings)
        elif arm == SW:
            rows = [swarm(engine, batch[0], caps, settings["final_cap"])]
        else:
            rows = references(engine, batch, arm, caps, settings["final_cap"])
        for item, row in zip(batch, rows, strict=True):
            save_result(part, arm, item, row)
    return True


def projection(training, settings, current_link_seconds):
    path = RESULTS / "H1/projection.json"
    if not path.is_file():
        first = training[:5]
        rates = {}
        # Concurrent LT requests share one interval per batch.
        for arm, width in ((SW, 1), (VOTE, 1), (LONG, 2), (SHORT, 4)):
            batches = groups(arm, first, width)
            recent = [[read(metrics_path("H1", arm, item)) for item in batch] for _, batch in batches]
            rates[arm] = sum(max(row["wall_seconds"] for row in records) +
                             sum(row["checker_seconds"] for row in records) for records in recent) / len(first)
        spent = repaired_seconds("H1") + current_link_seconds
        seconds = before_seconds("H1") + len(training) * spent / len(first)
        write_json(path, {"projection_seconds": seconds, "seconds_per_item": rates, "first_five_gpu_seconds": spent,
                          "over_cap": seconds > CAPS["H1"], "items": [item.task.id for item in first],
                          "settings": settings})
    return read(path)


def complete(part, **extra):
    write_json(RESULTS / part / "summary.json", {"part": part, "complete": True, **extra})


def timing_probe(engine):
    from .ours_a68 import probe_request

    sample, = engine.generate([probe_request(engine)])
    telemetry = check_output(["nvidia-smi", "-q", "-d", "CLOCK,POWER,TEMPERATURE,PERFORMANCE"],
                             text=True, timeout=5)
    return {"call": sample, "decode_tokens_per_second": decode_rate(sample),
            "host_load_average": getloadavg(), "gpu_telemetry": telemetry}


def run_part(part, limit):
    if REPAIR_STOP.exists() or not REPAIRED_LABELS.is_file():
        raise SystemExit(75)
    started = monotonic()
    stop = started + limit
    training = repaired_items("train")
    settings = read(T2_SETTINGS)["T2"]
    caps = read(CALIBRATION) if part in ("H1", "H2") else None
    engine = Engine("qwen35_9b", True, max_context=CONTEXT, record_token_timing=True,
                    async_scheduling=False, logits_processors=["swarm.ours_a31_logits:ThinkingAndPostLimits"])
    try:
        if part == "cheap":
            sequence = [(arm, batch) for split in (changed_items("train"), changed_items("validation"))
                        for arm in CHEAP for _, batch in groups(arm, split, 8)]
            if run_groups(part, sequence, engine, stop, caps, settings):
                complete(part)
        elif part == "calibration":
            write_json(CALIBRATION, calibrate(engine, training[0].task, settings["final_cap"]))
        elif part == "H1":
            first, tail = training[:5], training[5:]
            if not run_groups(part, long_groups(first), engine, stop, caps, settings):
                return
            projection(training, settings, monotonic() - started)
            needed = long_groups(tail, include_vote=False)
            optional = groups(VOTE, tail, 1)
            if not run_groups(part, needed, engine, stop, caps, settings):
                return
            if run_groups(part, optional, engine, stop, caps, settings):
                complete(part, vote_budget_limited=False)
            elif remaining(part) - (monotonic() - started) < \
                    estimated_seconds(part, VOTE, tail[:1]) + RESERVE + 120:
                complete(part, vote_budget_limited=True)
        elif part == "H2":
            blocks = validation_blocks(repaired_items("validation"))
            index = next((index for index in range(len(blocks))
                          if not (RESULTS / part / f"block_{index + 1:02}.json").is_file()), len(blocks))
            if index == len(blocks):
                complete(part, blocks=len(blocks))
                return
            sequence = long_groups(blocks[index], include_vote=index < 5)
            if run_groups(part, sequence, engine, stop, caps, settings):
                write_json(RESULTS / part / f"block_{index + 1:02}.json",
                           {"items": [item.task.id for item in blocks[index]], "block": index + 1,
                            "timing": timing_probe(engine)})
                if index == len(blocks) - 1:
                    complete(part, blocks=len(blocks))
            if (ROOT / "queue/a31_h2.stop").exists() and not (RESULTS / part / "summary.json").exists():
                stop_validation()
    finally:
        write_json(RESULTS / part / "last_link.json",
                   {"seconds": monotonic() - started, "model_load_seconds": engine.load_seconds,
                    "inference_stack": engine.stack, "settings": settings})
        engine.close()


def stop_validation():
    complete("H2", stopped_by_author=True, blocks=len(list((RESULTS / "H2").glob("block_*.json"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("cheap", "calibration", "H1", "H2"))
    parser.add_argument("--remaining", action="store_true")
    parser.add_argument("--author-stopped", action="store_true")
    parser.add_argument("--reuse-calibration", action="store_true")
    parser.add_argument("--limit", type=int, default=LINK)
    args = parser.parse_args()
    if args.remaining:
        print(remaining(args.part))
    elif args.reuse_calibration:
        if args.part != "calibration" or REPAIR_STOP.exists() or not REPAIRED_LABELS.is_file():
            parser.error("--reuse-calibration requires the frozen repair and the calibration part")
        saved = reusable_calibration(repaired_items("train"))
        if saved is None:
            raise SystemExit(3)
        write_json(CALIBRATION, saved)
    elif args.author_stopped:
        if args.part != "H2" or not (ROOT / "queue/a31_h2.stop").exists():
            parser.error("--author-stopped requires the author's H2 stop marker")
        stop_validation()
    else:
        run_part(args.part, args.limit)


if __name__ == "__main__":
    guarded(main)
