"""Amendment 16 opposite-branch replays and reader credit."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
from shutil import rmtree
from statistics import mean, pstdev
from time import monotonic

from . import ours_v4_train as stage_c
from .engine import Request
from .ours_a13 import QWEN, TOKEN_FIELDS, row_file
from .ours_a13_relay import episode, is_answerer, run_batch
from .ours_a13_train import score_answerer_group
from .ours_a15 import OUT as P_OUT
from .ours_v3 import compact, read, source
from .ours_v4 import VALUE_PROMPTS, check_card, sentences
from .runtime import ROOT, SEED, guarded, snapshot, write_json
from .tasks import stable_seed

OUT = ROOT / "results/train_a16"
CAP = 4 * 3600
PROCESSOR = "swarm.ours_a16_logits:FirstTokenProcessor"


def factual_options(row):
    return {"label": row["cell"], "initial_board": row["waves"][0]["board_before"],
            "triggered_relay": True, "train_answerer": True}


def answerer_seeds(row):
    factual = [wave.get("answerer_samples", [wave["answerer"]]) for wave in row["waves"] if wave["answerer"]]

    def seed(index, sample, query):
        if index < len(factual):
            return factual[index][sample]["seed"]
        return stable_seed(SEED, query.episode, "branch-answerer", index, sample)

    return seed


def end_return(row):
    if row["answer"] is None:
        return 0.0
    kept = [call["reward"] for call in row["waves"][-1]["answerer_samples"] if call["reward"] is not None]
    return mean(kept)


def advantages(starts_value, posted, probability, factual, alternative, same_branch):
    """Return the raw first-token and subsequent-token coefficients in §1."""
    if same_branch:
        return 0.0, 0.0
    difference = factual - alternative
    if starts_value:
        # A rejected VALUE equals the empty branch for the §1 estimator.
        return ((1 - probability) * difference, difference) if posted else (0.0, 0.0)
    return probability * difference, probability * difference


def branch_episode(item, factual, target_wave, target_reader, forced):
    """Use the recorded trajectory through the edit and sample only its continuation."""
    saved_wave = factual["waves"][target_wave - 1]
    edited = {**saved_wave, "readers": [
        {**write, "call": forced if forced is not None else {**write["call"], "text": "NONE"}}
        if write["reader"] == target_reader else write for write in saved_wave["readers"]
    ]}
    runtime = episode(item, factual["width"], ordinal=factual["replicate"], replay=True,
                      factual_prefix=factual["waves"][:target_wave - 1], edited_wave=edited,
                      answerer_seed=answerer_seeds(factual), **factual_options(factual))
    calls = []
    queries = next(runtime)
    while True:
        responses = yield queries
        calls.extend(compact(call) for call in responses)
        try:
            queries = runtime.send(responses)
        except StopIteration as finished:
            row = finished.value
            for wave in row["waves"][target_wave:]:
                if "answerer_samples" in wave:
                    score_answerer_group(item, row["em"], wave)
            seconds = max(call["end"] for call in calls) - min(call["start"] for call in calls)
            return {"return": end_return(row), "answer": row["answer"],
                    "differences": replay_differences(factual, row, target_wave, target_reader), "calls": calls,
                    "wall_seconds": seconds, "gpu_seconds": seconds,
                    **{key: sum(call[key] for call in calls) for key in TOKEN_FIELDS}}


def replay_differences(factual, replay, wave, reader):
    old, new = (row["waves"][wave - 1:] for row in (factual, replay))
    differences = {
        "boards_changed": sum(a["board"] != b["board"] for a, b in zip(old, new)) + abs(len(old) - len(new)),
        "other_same_wave_checks_changed": sum((a["check"], a["posted"]) != (b["check"], b["posted"])
                                              for a, b in zip(old[0]["readers"], new[0]["readers"], strict=True)
                                              if a["reader"] != reader),
        "final_answer_changed": int(factual["answer"] != replay["answer"]),
    }
    old_readers, new_readers = ({(w["wave"], write["reader"]): write["call"]["text"]
                                 for w in waves[1:] for write in w["readers"]} for waves in (old, new))
    old_answers, new_answers = ([call["text"] for w in waves[1:]
                                 for call in w.get("answerer_samples", [w["answerer"]] if w["answerer"] else [])]
                                 for waves in (old, new))
    differences.update(
        reader_outputs_changed=sum(old_readers[key] != new_readers[key] for key in old_readers.keys() & new_readers.keys()),
        reader_outputs_added=len(new_readers.keys() - old_readers.keys()),
        reader_outputs_removed=len(old_readers.keys() - new_readers.keys()),
        answerer_outputs_changed=sum(a != b for a, b in zip(old_answers, new_answers)),
        answerer_outputs_added=max(0, len(new_answers) - len(old_answers)),
        answerer_outputs_removed=max(0, len(old_answers) - len(new_answers)),
    )
    return differences


def run_branches(engine, branches):
    pending = {key: (branch, next(branch)) for key, branch in branches.items()}
    results = {}
    while pending:
        answerers = any(is_answerer(queries[0]) for _, queries in pending.values())
        group = [(key, branch, queries) for key, (branch, queries) in pending.items()
                 if is_answerer(queries[0]) == answerers]
        replies = iter(engine.generate([query for _, _, queries in group for query in queries]))
        for key, branch, queries in group:
            try:
                pending[key] = branch, branch.send(list(islice(replies, len(queries))))
            except StopIteration as finished:
                results[key] = finished.value
                del pending[key]
    return results


def forced_request(row, write, value_token):
    call = write["call"]
    return Request(row["problem"], row["episode"], call["action"], "",
                   stable_seed(call["seed"], "forced-value"), call["cap"],
                   thinking=call["thinking"], temperature=call["temperature"], input_ids=call["prompt_ids"],
                   system=VALUE_PROMPTS["system"], logprobs=0, force_first_token=value_token)


def would_post(task, wave, reader, numbered, forced):
    accepted = [card for card in wave["board"] if card["wave"] == wave["wave"] and card["reader"] < reader]
    status, *_ = check_card(forced["text"], reader, numbered, task.question, wave["board_before"], accepted,
                            value_only=True, reject_duplicate_value=True)
    return status == "posted"


def replay_group(engine, items, rows, value_token, evaluator=None):
    start = monotonic()
    events, requests, candidates, branches = [], [], [], {}
    for item, row in zip(items, rows, strict=True):
        task = item.policy_input()
        numbered = [sentences(task, hand) for hand in task.policy_evidence_indices(row["share_count"])]
        factual_return = None if evaluator else end_return(row)
        for wave, write in stage_c.reader_writes(row):
            reader = write["reader"]
            starts_value = write["call"]["completion_ids"][:1] == [value_token]
            key = len(events)
            events.append({"episode": row["episode"], "wave": wave["wave"], "reader": reader,
                           "posted": write["posted"], "starts_value": starts_value, "factual_return": factual_return})
            if write["posted"]:
                assert starts_value
                branches[key] = (item, row, wave["wave"], reader, None)
            elif not starts_value:
                candidates.append((key, item, row, wave, reader, numbered[reader]))
                requests.append(forced_request(row, write, value_token))
    forced_calls = engine.generate(requests) if requests else []
    for (key, item, row, wave, reader, numbered), call in zip(candidates, forced_calls, strict=True):
        assert call["completion_ids"][:1] == [value_token]
        events[key]["forced"] = compact(call)
        if would_post(item.policy_input(), wave, reader, numbered, call):
            branches[key] = (item, row, wave["wave"], reader, call)
    started_replay = monotonic()
    if evaluator:
        extra = evaluator(engine, branches, events)
    else:
        extra = {}
        for key, replay in run_branches(engine, {key: branch_episode(*args) for key, args in branches.items()}).items():
            events[key]["replay"] = replay
    stop = monotonic()
    return {"events": events, "force_gpu_seconds": started_replay - start,
            "replay_gpu_seconds": stop - started_replay if branches else 0.0,
            "wall_seconds": stop - start, "gpu_seconds": stop - start,
            "inference_stack": engine.stack, **extra}


def value_start(tokenizer):
    return tokenizer.encode("VALUE:", add_special_tokens=False)[0]


def collect_branches(engine, rows, dest, evaluator=None):
    token = value_start(engine.tokenizer)
    items = stage_c.train_items([row["problem"] for row in rows])
    events, stats, inputs = [], Counter(), []
    for offset in range(0, len(rows), 4):
        path = dest / "branches" / f"{offset:02}.json"
        if not path.is_file():
            write_json(path, replay_group(engine, items[offset:offset + 4], rows[offset:offset + 4], token, evaluator))
        piece = read(path)
        inputs.append(source(path))
        events.extend(piece["events"])
        stats.update({key: piece[key] for key in ("force_gpu_seconds", "replay_gpu_seconds", "gpu_seconds", "wall_seconds")})
        if evaluator:
            stats.update(piece["evaluator"])
    forced = [event["forced"] for event in events if "forced" in event]
    replayed = [event["replay"] for event in events if "replay" in event]
    calls = [call for replay in replayed for call in replay["calls"]]
    differences = Counter()
    for replay in replayed:
        differences.update(replay["differences"])
    return events, token, {**stats, "inputs": inputs, "reader_outputs": len(events), "replayed": len(replayed),
                           "forced": len(forced), "value_start_token": token,
                           "rejected_value_starts": sum(e["starts_value"] and not e["posted"] for e in events),
                           "differences": dict(differences),
                           "force_tokens": {key: sum(call[key] for call in forced) for key in TOKEN_FIELDS},
                           "replay_tokens": {key: sum(call[key] for call in calls) for key in TOKEN_FIELDS}}


def reader_credit(policy, engine, base, rows, pad, padding, dest, evaluator=None, *, unnormalized=False):
    import torch

    from .ours_a12 import replay, training_replay_batches

    events, token, stats = collect_branches(engine, rows, dest, evaluator)
    observations = [(row, wave, write) for row in rows for wave, write in stage_c.reader_writes(row)]
    targets = [({**write["call"], "completion_ids": [token], "sample_logprobs": [0.0]}, index)
               for index, (_, _, write) in enumerate(observations)]
    probabilities = {}
    with torch.no_grad():
        for batch in training_replay_batches(base, targets):
            logp, _ = replay(policy, batch, pad, padding)
            probabilities.update((index, value) for (_, index), value in
                                 zip(batch, logp[:, 0].exp().tolist(), strict=True))
    coefficients = []
    for i, ((row, wave, write), event) in enumerate(zip(observations, events, strict=True)):
        assert (row["episode"], wave["wave"], write["reader"]) == (
            event["episode"], event["wave"], event["reader"])
        old_return = event["factual_return"]
        branch = event.get("replay")
        coefficients.append(advantages(event["starts_value"], event["posted"],
                                       probabilities[i], old_return, branch["return"] if branch else old_return,
                                       branch is None))
    mass = sum(max(0, first) for first, _ in coefficients)
    divisor = 1 if unnormalized else mass
    actions, measured = defaultdict(list), defaultdict(list)
    items = stage_c.train_items([row["problem"] for row in rows])
    support = {}
    for item, row in zip(items, rows, strict=True):
        support[item.id] = [bool(set(hand).intersection(item.supporting))
                            for hand in item.policy_input().policy_evidence_indices(row["share_count"])]
    for (row, wave, write), (first, rest) in zip(observations, coefficients, strict=True):
        weights = (first / divisor, rest / divisor) if divisor else (0.0, 0.0)
        if any(weights) and write["call"]["completion_ids"]:
            actions[row["problem"]].append((write["call"], weights))
        if wave["wave"] == 1:
            group = "supporting" if support[row["problem"]][write["reader"]] else "other"
            measured[group].append((weights[0], write["check"] == "none"))
    stats["wave1"] = {key: {"outputs": len(values),
                            "mean_first_token_advantage": mean(a for a, _ in values),
                            "none_share": mean(none for _, none in values)}
                      for key, values in measured.items()}
    stats["positive_mass"] = mass
    if evaluator:
        stats["advantages"] = {}
        first_values, later_values = [], []
        for (_, _, write), (first, later) in zip(observations, coefficients, strict=True):
            if tokens := len(write["call"]["completion_ids"]):
                first_values.append(first / divisor if divisor else 0.0)
                later_values.extend([later / divisor if divisor else 0.0] * (tokens - 1))
        for name, values in (("first_token", first_values), ("later_tokens", later_values)):
            stats["advantages"][name] = {"mean": mean(values), "sd": pstdev(values),
                                          "zero_share": mean(value == 0 for value in values)} if values else None
    return actions, stats


def p_injections(base, step, items):
    path = P_OUT / base / "P" / f"update_{step}" / "rollout.json"
    p = read(path)
    assert [item.id for item in items] == [row["problem"] for row in p["rows"]]
    boards = {row["problem"]: board[0] for row in p["rows"]
              if (board := row["waves"][0]["board_before"])}
    assert set(boards) == set(p["injected"])
    return set(p["injection_chosen"]), boards


def factual_cases():
    directory = P_OUT / QWEN / "P/evaluation_8/ungated"
    return [(item, row_file(directory, item)) for item in stage_c.problems()[:8]]


def recorded_training_cases():
    path = P_OUT / QWEN / "P/update_8/rollout.json"
    return path, read(path)["rows"][:8]


def historical_counts():
    from transformers import AutoTokenizer

    token = value_start(AutoTokenizer.from_pretrained(snapshot(QWEN), local_files_only=True))
    histogram, inputs = Counter(), []
    for update in range(1, 9):
        path = P_OUT / QWEN / f"P/update_{update}/rollout.json"
        inputs.append(source(path))
        for row in read(path)["rows"]:
            for _, write in stage_c.reader_writes(row):
                starts = write["call"]["completion_ids"][:1] == [token]
                assert starts or not write["posted"]
                histogram[starts, write["posted"]] += 1
    training_path, rows = recorded_training_cases()
    inventory = []
    for row in rows:
        outputs = [write for _, write in stage_c.reader_writes(row)]
        posted = sum(write["posted"] for write in outputs)
        forced = sum(write["call"]["completion_ids"][:1] != [token] for write in outputs)
        inventory.append({"problem": row["problem"], "posted_replays": posted,
                          "forced_candidates": forced, "maximum_replays": posted + forced})
    result = {"value_start_token": token, "posted": histogram[True, True],
              "value_started_rejected": histogram[True, False], "other": histogram[False, False],
              "inventory": inventory, "inventory_source": source(training_path), "inputs": inputs}
    write_json(OUT / QWEN / "p_cpu.json", result)
    return result


def factual_check(engine):
    from .ours_a12 import select_adapter
    from .ours_a42 import qwen_serving_adapter

    target = OUT / QWEN / "factual_replay.json"
    if target.is_file():
        return
    adapter = ROOT / "adapters/train_a15" / QWEN / "P/update_8"
    export = qwen_serving_adapter(adapter)
    start = monotonic()
    try:
        select_adapter(engine, export, 8)
        cases = factual_cases()
        originals = [read(path) for _, path in cases]
        replays = run_batch(engine, [(item, row["replicate"], {**factual_options(row),
                             "answerer_seed": answerer_seeds(row)})
                            for (item, _), row in zip(cases, originals, strict=True)], stage_c.WIDTH)
        checks = [{"problem": old["problem"], "final_board_match": old["waves"][-1]["board"] == new["waves"][-1]["board"],
                   "all_boards_match": [w["board"] for w in old["waves"]] == [w["board"] for w in new["waves"]],
                   "answer_match": old["answer"] == new["answer"], "replay": new}
                  for old, new in zip(originals, replays, strict=True)]
        seconds = monotonic() - start
        calls = [call for row in replays for call in stage_c.all_calls(row)]
        write_json(target, {"cases": checks, "gpu_seconds": seconds, "wall_seconds": seconds,
                            "inference_stack": engine.stack,
                            **{key: sum(call[key] for call in calls) for key in TOKEN_FIELDS},
                            "inputs": [*(source(path) for _, path in cases),
                                       source(adapter / "adapter_model.safetensors")]})
    finally:
        select_adapter(engine, None, 0)
        if export.is_dir():
            rmtree(export)


def main():
    from .ours_a12 import budget_used

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("remaining", "historical-counts"))
    args = parser.parse_args()
    if args.action == "remaining":
        print(max(0, CAP - budget_used(QWEN) - 16))
    else:
        print(historical_counts())


if __name__ == "__main__":
    guarded(main)
