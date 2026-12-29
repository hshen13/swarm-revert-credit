"""Run the registered Amendment 09a selection grid and fixed confirmation."""
import argparse
from dataclasses import asdict, replace
from itertools import islice, product
from statistics import mean, median

from .ours_v2 import variants
from .ours_v3 import (
    BASE_SWITCHES, CELLS, GRID_PROMPTS, OUT, PLAN, REFERENCES, Switches, read, reference_request,
    reference_result, run_item, source,
)
from .runtime import ROOT, guarded, write_json
from .smoke import qualified_engine
from .tasks import load_problems

GRID = OUT / "combinations"
GRID_PLAN = ROOT / "plan/smoke_v3_grid.json"
WIDTH = 16
FACTOR_LEVELS = {
    "board": ("on", "off"), "check": ("quote", "none"), "reader": ("short", "think"),
    "answerer": ("early", "final"),
}
EXTRA_LEVELS = {"attempts": (1, 2, 4), "plan": ("none", "hops"), "probe": ("off", "on"), "vote": ("off", "on")}
LEVELS = {**FACTOR_LEVELS, **EXTRA_LEVELS}
FACTORIAL = {}
for levels in product(*FACTOR_LEVELS.values()):
    setting = Switches(**dict(zip(FACTOR_LEVELS, levels, strict=True)))
    key = "base" if setting == BASE_SWITCHES else "factorial-" + "-".join(levels)
    FACTORIAL[key] = setting
ONE_SWITCH = {
    f"{key}-{level}": replace(BASE_SWITCHES, **{key: level})
    for key, levels in EXTRA_LEVELS.items() for level in levels[1:]
}
FIXED = {
    "accuracy": Switches(reader="think", answerer="final", attempts=2, plan="hops", probe="on", vote="on"),
    "speed": replace(BASE_SWITCHES, reader_cap=48),
}
SELECTION_CELLS = {**FACTORIAL, **ONE_SWITCH, **FIXED}


def items(start, stop):
    rows = list(islice(load_problems("musique", "dev"), start, stop))
    assert len(rows) == stop - start
    return rows


def prepare():
    base_plan = read(PLAN)
    selection, confirmation = items(50, 100), items(100, 200)
    assert [item.id for item in selection] == base_plan["items"]
    assert all(
        all(item.policy_input().policy_evidence(WIDTH // attempts))
        for item in [*selection, *confirmation] for attempts in EXTRA_LEVELS["attempts"]
    ), "At least one evidence share is empty"
    plan = {
        "amendment_09_plan": source(PLAN), "selection": base_plan["items"],
        "confirmation": [item.id for item in confirmation], "width": WIDTH,
        "prompts": {**base_plan["prompts"], **GRID_PROMPTS},
        "cells": {key: asdict(settings) for key, settings in SELECTION_CELLS.items()},
        "best_level_rule": "Mean cell EM, then median of cell median seconds, then registered level order.",
        "reference_settings": base_plan["reference_settings"],
    }
    if GRID_PLAN.is_file():
        assert read(GRID_PLAN) == plan, "The Amendment 09a plan is already frozen"
    else:
        write_json(GRID_PLAN, plan)


def row_path(folder, label, problem_id):
    return folder / label / (problem_id.replace(":", "_") + ".json")


def folder_for(base, phase, label):
    if phase == "selection" and (label == "base" or label in REFERENCES):
        return OUT / base, "b16" if label == "base" else label
    return GRID / base / phase, label


def measure(base, phase, label, identifiers, reader=read):
    folder, label = folder_for(base, phase, label)
    paths = [row_path(folder, label, key) for key in identifiers]
    return [reader(path) for path in paths if path.is_file()]


def rank(rows):
    return mean(row["em"] for row in rows), median(row["seconds"] for row in rows)


def best_levels(rows):
    chosen = {}
    for key, levels in LEVELS.items():
        def score(level):
            cells = [rank(rows[label]) for label, setting in {**FACTORIAL, **ONE_SWITCH}.items()
                     if getattr(setting, key) == level]
            return mean(em for em, _ in cells), -median(seconds for _, seconds in cells)
        chosen[key] = max(levels, key=score)
    return Switches(**chosen)


def choose(rows, reference):
    ranked = sorted(rows, key=lambda label: (-rank(rows[label])[0], rank(rows[label])[1]))
    selected = next((label for label in ranked if reference is not None and rank(rows[label])[1] <= reference), None)
    return {"selected": selected, "highest_em": ranked[0], "default_reference_median_seconds": reference}


def run_cell(engine, base, phase, label, rows, plan, setting, labels=None):
    folder, label = folder_for(base, phase, label)
    pending = [item for item in rows if not row_path(folder, label, item.id).is_file()]
    if not pending:
        return
    assert engine.reset_cache()
    for item in pending:
        result = run_item(engine, item, WIDTH, plan["prompts"], setting, labels)
        write_json(row_path(folder, label, item.id), result)
    print(f"{base} {phase} {label}: {len(rows)} tasks", flush=True)


def run_references(engine, base, rows, plan):
    for label in REFERENCES:
        folder, _ = folder_for(base, "confirmation", label)
        pending = [(index, item, path) for index, item in enumerate(rows)
                   if not (path := row_path(folder, label, item.id)).is_file()]
        if not pending:
            continue
        assert engine.reset_cache()
        untimed = []
        for index, item, path in pending:
            request = reference_request(base, label, item, plan)
            if label == "long_thinking" and index >= 20:
                untimed.append((item, path, request))
                continue
            call, = engine.generate([request])
            write_json(path, reference_result(label, item, call))
        for (item, path, _), call in zip(untimed, engine.generate([entry[2] for entry in untimed]), strict=True):
            row = reference_result(label, item, call)
            row["seconds"] = None
            write_json(path, row)
        print(f"{base} confirmation {label}: {len(rows)} tasks", flush=True)


def run(base):
    plan = read(GRID_PLAN)
    selection, confirmation = items(50, 100), items(100, 200)
    assert [item.id for item in selection] == plan["selection"]
    assert [item.id for item in confirmation] == plan["confirmation"]
    settings = {label: Switches(**setting) for label, setting in plan["cells"].items()}
    engine = qualified_engine(base, prefix_cache=True, max_context=40960, text_stops=True,
                              record_token_timing=True)
    try:
        labels = variants(engine.tokenizer)
        write_json(GRID / base / "engine.json", {
            "stack": engine.stack, "load_seconds": engine.load_seconds, "plan": source(GRID_PLAN),
            "probe_variants": labels,
        })
        for label, setting in settings.items():
            if label != "base":
                run_cell(engine, base, "selection", label, selection, plan, setting, labels)

        identifiers = plan["selection"]
        measured = {label: measure(base, "selection", label, identifiers) for label in settings}
        if not all(len(rows) == len(selection) for rows in measured.values()):
            print(f"{base} selection grid is missing completed Amendment 09 base data.", flush=True)
            return
        best = best_levels(measured)
        existing = next((label for label, setting in settings.items() if setting == best), None)
        best_record = {"best_levels": asdict(best), "best_levels_cell": existing or "best-of-each"}
        write_json(GRID / base / "best_of_each.json", best_record)
        if existing is None:
            existing = "best-of-each"
            settings[existing] = best
            run_cell(engine, base, "selection", existing, selection, plan, best, labels)
            measured[existing] = measure(base, "selection", existing, identifiers)
        reference = measure(base, "selection", "default", identifiers)
        threshold = median(row["seconds"] for row in reference) if len(reference) == len(selection) else None
        choice = {**choose(measured, threshold), **best_record}
        write_json(GRID / base / "selection.json", choice)

        for label in dict.fromkeys(("base", choice["selected"], choice["highest_em"])):
            if label is not None:
                run_cell(engine, base, "confirmation", label, confirmation, plan, settings[label], labels)
        run_references(engine, base, confirmation, plan)
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", *CELLS))
    args = parser.parse_args()
    prepare() if args.action == "prepare" else run(args.action)


if __name__ == "__main__":
    guarded(main)
