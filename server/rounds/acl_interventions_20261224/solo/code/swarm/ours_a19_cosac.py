"""COSAC reward fits and policy-only continuations for the Stage D relay."""

from collections import defaultdict
from statistics import mean
from time import monotonic

from .ours_a13 import TOKEN_FIELDS
from .ours_a16 import run_branches
from .ours_a19_c3 import alternative_request, continue_alternative, decisions
from .ours_a19_credit import cosac_coefficients
from .ours_v3 import check_answer, compact, read
from .runtime import write_json
from .scoring import qa_normalize


DRAWS = 4


def features(row):
    result = set()
    for wave in row["waves"]:
        turn = wave["wave"]
        for write in wave["readers"]:
            value = ("value", qa_normalize(write["card"]["value"])) if write["posted"] else (
                "none" if write["check"] == "none" else "invalid", "")
            result.add((turn, str(write["reader"]), *value))
        if wave["answerer"] is not None:
            text = wave["answerer"]["text"]
            answer = check_answer(text)
            result.add((turn, "answerer", "answer", qa_normalize(answer)) if answer else (
                turn, "answerer", "more" if not wave["final_answerer"] and text.strip() == "MORE" else "invalid", ""))
    return result


def fit(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["problem"]].append((features(row), row["em"]))
    fitted = {}
    for task, group in groups.items():
        observed = sorted(set().union(*(active for active, _ in group)))
        design = [[float(key in active) for key in observed] for active, _ in group]
        fitted[task] = dict(zip(observed, cosac_coefficients(design, [reward for _, reward in group], 1.0), strict=True))
    return fitted


def score_alternative(item, row, wave, reader, call, draw, fitted, branches, key):
    if reader is None and (wave["final_answerer"] or call["text"].strip() != "MORE"):
        last_wave = {**wave, "readers": [], "answerer": call}
        fictitious = {"waves": [*row["waves"][:wave["wave"] - 1], last_wave]}
        return sum(fitted.get(feature, 0.0) for feature in features(fictitious))
    branches[key] = continue_alternative(item, row, wave, reader, call, draw, method="COSAC", score_outcome=False)
    return None


def score_batch(engine, items, batch, models):
    started = monotonic()
    requests = [alternative_request(row, call, draw, "COSAC") for row, _, _, call in batch for draw in range(DRAWS)]
    generated = engine.generate(requests)
    alternatives = iter(generated)
    branches, predicted, distinct = {}, {}, []
    for index, (row, wave, reader, call) in enumerate(batch):
        item = items[row["problem"]]
        model = models[row["problem"]]
        candidates = [next(alternatives) for _ in range(DRAWS)]
        distinct.append(len({candidate["text"] for candidate in candidates}))
        for draw, candidate in enumerate(candidates):
            for replace, use in enumerate((call, candidate)):
                key = index, replace, draw
                value = score_alternative(item, row, wave, reader, use, draw, model, branches, key)
                if value is not None:
                    predicted[key] = value
    continuations = run_branches(engine, branches)
    for key, continuation in continuations.items():
        row = batch[key[0]][0]
        model = models[row["problem"]]
        predicted[key] = sum(model.get(feature, 0.0) for feature in features(continuation["row"]))
    events = []
    for index, (_, _, _, call) in enumerate(batch):
        held, replaced = ([predicted[index, branch, draw] for draw in range(DRAWS)] for branch in (0, 1))
        events.append({"call": call["action"], "seed": call["seed"], "held": held, "replaced": replaced,
                       "advantage": mean(held) - mean(replaced), "distinct_replacements": distinct[index]})
    calls = [*(compact(call) for call in generated),
             *(call for result in continuations.values() for call in result["calls"])]
    elapsed = monotonic() - started
    return {"events": events, "calls": calls, "continuations": len(branches),
            "gpu_seconds": elapsed, "wall_seconds": elapsed,
            **{field: sum(call[field] for call in calls) for field in TOKEN_FIELDS}}


def collect_actions(engine, items, rows, destination):
    started = monotonic()
    fitted = fit(rows)
    fit_seconds = monotonic() - started
    actions = []
    totals = dict.fromkeys((*TOKEN_FIELDS, "gpu_seconds", "wall_seconds", "continuations"), 0)
    contexts = list(decisions(rows))
    for offset in range(0, len(contexts), 4):
        local = contexts[offset:offset + 4]
        path = destination / "cosac" / f"{offset:04}.json"
        if not path.is_file():
            write_json(path, score_batch(engine, items, local, fitted))
        saved = read(path)
        for key in totals:
            totals[key] += saved[key]
        for (_, _, _, call), event in zip(local, saved["events"], strict=True):
            if call["completion_ids"]:
                actions.append((call, event["advantage"]))
    return actions, {**totals, "fit_seconds": fit_seconds, "fitted_tasks": len(fitted), "decisions": len(contexts)}
