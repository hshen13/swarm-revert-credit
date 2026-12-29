"""Paired reader-removal rollouts for SHARP and CCPO."""

from dataclasses import replace
from statistics import mean, pvariance
from time import monotonic

from .ours_a13 import TOKEN_FIELDS
from .ours_a13_relay import run_batch
from .ours_a16 import factual_options
from .ours_a19_credit import ccpo_answerer_rewards, ccpo_reader_rewards, grpo_advantages, sharp_rewards
from .ours_v3 import check_answer, compact, read
from .ours_v4 import VALUE_CARD, VALUE_PROMPTS, answer_request
from .runtime import write_json
from .scoring import score_problem
from .tasks import stable_seed


ANSWERER = "answerer"


def trajectories(row):
    actions = {reader: [] for reader in range(row["width"])}
    actions[ANSWERER] = []
    for wave in row["waves"]:
        for write in wave["readers"]:
            actions[write["reader"]].append(write["call"])
        if wave["answerer"] is not None:
            actions[ANSWERER].append(wave["answerer_samples"][0])
    return actions


def measure_batch(engine, items, rows, solo, *, seed_offset=0):
    started = monotonic()
    scenarios = [(row, slot) for row in rows for slot in range(row["width"])]
    outcomes = {row["episode"]: {"removed": [], "solo": None} for row in rows}
    costs = []
    for offset in range(0, len(scenarios), 4):
        group = scenarios[offset:offset + 4]
        indexed = [(items[row["problem"]], row["replicate"], {**factual_options(row), "excluded_readers": (slot,)})
                   for row, slot in group]
        # Keep the sampled seed paired with the factual episode after masking a reader.
        ablated_rows = run_batch(engine, indexed, group[0][0]["width"], seed_offset=seed_offset)
        for (row, slot), ablated in zip(group, ablated_rows, strict=True):
            entry = outcomes[row["episode"]]
            assert slot == len(entry["removed"])
            entry["removed"].append(ablated["em"])
            for wave in ablated["waves"]:
                costs.extend({**write["call"], "scenario": row["episode"], "excluded_reader": slot}
                             for write in wave["readers"])
                if wave["answerer"] is not None:
                    costs.append({**wave["answerer"], "scenario": row["episode"], "excluded_reader": slot})
    if solo:
        requests = []
        for row in rows:
            call = answer_request(items[row["problem"]].policy_input(), row["episode"], 1, (), True,
                                  VALUE_PROMPTS, prime=True)
            requests.append(replace(call, adapter=True, seed=stable_seed(call.seed, "CCPO-solo")))
        for row, result in zip(rows, engine.generate(requests), strict=True):
            outcomes[row["episode"]]["solo"] = score_problem(check_answer(result["text"]), items[row["problem"]])[0]
            costs.append({**compact(result), "scenario": row["episode"], "excluded_reader": None})
    elapsed = monotonic() - started
    return {"outcomes": outcomes, "calls": costs, "gpu_seconds": elapsed, "wall_seconds": elapsed,
            "reader_removals": len(scenarios), "solo_calls": len(rows) if solo else 0,
            **{field: sum(call[field] for call in costs) for field in TOKEN_FIELDS}}


def measure(engine, items, rows, destination, *, solo, seed_offset=0):
    outcomes = {}
    totals = dict.fromkeys((*TOKEN_FIELDS, "gpu_seconds", "wall_seconds", "reader_removals", "solo_calls"), 0)
    for offset in range(0, len(rows), 4):
        path = destination / "ablations" / f"{offset:02}.json"
        if not path.is_file():
            write_json(path, measure_batch(engine, items, rows[offset:offset + 4], solo, seed_offset=seed_offset))
        block = read(path)
        outcomes.update(block["outcomes"])
        for key in totals:
            totals[key] += block[key]
    return outcomes, totals


def process_scores(row):
    by_slot = [[] for _ in range(row["width"])]
    for wave in row["waves"]:
        for write in wave["readers"]:
            if VALUE_CARD.fullmatch(write["call"]["text"].strip()):
                by_slot[write["reader"]].append(write["check"] == "posted")
    return [mean(checks) if checks else 0 for checks in by_slot]


def grouped_actions(rows, rewards, *, normalize_tokens):
    by_problem = {}
    for row in rows:
        by_problem.setdefault(row["problem"], []).append(row)
    result = []
    for group in by_problem.values():
        actor_calls = [trajectories(row) for row in group]
        for actor in actor_calls[0]:
            weights = grpo_advantages([rewards[row["episode"]][actor] for row in group])
            for calls, weight in zip(actor_calls, weights, strict=True):
                result.extend((call, weight / len(call["completion_ids"]) if normalize_tokens else weight)
                              for call in calls[actor] if call["completion_ids"])
    return result


def sharp_actions(rows, outcomes):
    rewards = {}
    for row in rows:
        episode = row["episode"]
        readers, answerer = sharp_rewards(row["em"], outcomes[episode]["removed"], process_scores(row), 0)
        rewards[episode] = {**dict(enumerate(readers)), ANSWERER: answerer}
    return grouped_actions(rows, rewards, normalize_tokens=False)


def ema_moments(history, values):
    batch_center, batch_variance = mean(values), pvariance(values)
    if not history:
        return {"center": batch_center, "variance": batch_variance, "n": len(values)}
    return {"center": 0.99 * history["center"] + 0.01 * batch_center,
            "variance": 0.99 * history["variance"] + 0.01 * batch_variance,
            "n": history["n"] + len(values)}


def ccpo_actions(rows, outcomes, history):
    def moments(key):
        item = history.get(key)
        if item and item["n"] >= 50:
            variance = item["variance"]
            return item["center"], variance ** 0.5 if variance > 1e-6 else 1.0
        return None

    joint = [row["em"] for row in rows]
    saved = [outcomes[row["episode"]] for row in rows]
    solo = [entry["solo"] for entry in saved]
    raw = {"joint": joint, "solo": solo, "gain": [a - b for a, b in zip(joint, solo, strict=True)]}
    shaped = {}
    for slot in range(rows[0]["width"]):
        removed = [entry["removed"][slot] for entry in saved]
        key = str(slot)
        raw[key] = [a - b for a, b in zip(joint, removed, strict=True)]
        shaped[slot] = ccpo_reader_rewards(joint, removed, moments(key))
    shaped[ANSWERER] = ccpo_answerer_rewards(joint, solo, moments("gain"), moments("joint"), moments("solo"))
    rewards = {row["episode"]: {actor: values[i] for actor, values in shaped.items()}
               for i, row in enumerate(rows)}
    return grouped_actions(rows, rewards, normalize_tokens=True), {
        key: ema_moments(history.get(key), values) for key, values in raw.items()}
