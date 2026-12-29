"""C3 alternatives and independent continuations from recorded relay decisions."""

from time import monotonic

from .engine import Request
from .ours_a13 import TOKEN_FIELDS
from .ours_a13_relay import episode
from .ours_a16 import factual_options, run_branches
from .ours_a19_credit import c3_advantages
from .ours_v3 import check_answer, compact, read
from .runtime import write_json
from .scoring import score_problem
from .tasks import stable_seed


def decisions(rows):
    for row in rows:
        for wave in row["waves"]:
            if wave["answerer"] is not None:
                yield row, wave, None, wave["answerer_samples"][0]
            for write in wave["readers"]:
                yield row, wave, write["reader"], write["call"]


def alternative_request(row, call, index, method="C3"):
    return Request(row["problem"], row["episode"], call["action"], "",
                   stable_seed(call["seed"], method, "alternative", index), call["cap"],
                   thinking=call["thinking"], temperature=call["temperature"], input_ids=call["prompt_ids"],
                   logprobs=0)


def continue_alternative(item, row, wave, reader, call, draw, *, method="C3", score_outcome=True):
    options = factual_options(row)
    options["label"] += f":{method}:{call['seed']}:{draw}"
    wave_number = wave["wave"]
    edited = None if reader is None else {**wave, "readers": [
        {**write, "call": call} if write["reader"] == reader else write for write in wave["readers"]]}
    runtime = episode(item, row["width"], ordinal=row["replicate"],
                      factual_prefix=row["waves"][:wave_number - 1], edited_wave=edited, score_outcome=score_outcome,
                      **options)
    requests = next(runtime)
    if reader is None:
        # The one answerer alternative supplied by the caller already chose MORE.
        requests = runtime.send([call])
    calls = []
    while True:
        replies = yield requests
        calls.extend(compact(reply) for reply in replies)
        try:
            requests = runtime.send(replies)
        except StopIteration as stopped:
            return {"row": stopped.value, "calls": calls}


def evaluate_decisions(engine, items, batch):
    started = monotonic()
    queries = [alternative_request(row, call, sample)
               for row, wave, reader, call in batch
               for sample in range(1, 4 if reader is None and wave["final_answerer"] else 2)]
    sampled = engine.generate(queries)
    generated = iter(sampled)
    groups, terminal, branches = [], {}, {}
    for decision, (row, wave, reader, original) in enumerate(batch):
        item = items[row["problem"]]
        final = reader is None and wave["final_answerer"]
        calls = [original, *(next(generated) for _ in range(3 if final else 1))]
        groups.append(calls)
        for index, call in enumerate(calls):
            for draw in range(1 if final else 4):
                key = decision, index, draw
                if reader is None and (final or call["text"].strip() != "MORE"):
                    terminal[key] = score_problem(check_answer(call["text"]), item)[0]
                else:
                    branches[key] = continue_alternative(item, row, wave, reader, call, draw)
    continuations = run_branches(engine, branches)
    terminal.update((key, result["row"]["em"]) for key, result in continuations.items())
    events = []
    for decision, calls in enumerate(groups):
        returns = [[terminal[decision, index, draw] for draw in range(1 if len(calls) == 4 else 4)]
                   for index in range(len(calls))]
        distinct = len({call["text"] for call in calls})
        events.append({"alternatives": calls, "returns": returns,
                       "advantages": c3_advantages(returns), "distinct_outputs": distinct})
    extra_calls = [*(compact(call) for call in sampled),
                   *(call for branch in continuations.values() for call in branch["calls"])]
    elapsed = monotonic() - started
    return {"events": events, "calls": extra_calls, "continuation_rollouts": len(continuations),
            "wall_seconds": elapsed, "gpu_seconds": elapsed,
            **{field: sum(call[field] for call in extra_calls) for field in TOKEN_FIELDS}}


def collect_actions(engine, items, rows, destination):
    actions = []
    totals = dict.fromkeys((*TOKEN_FIELDS, "wall_seconds", "gpu_seconds", "continuation_rollouts", "decisions"), 0)
    contexts = list(decisions(rows))
    for offset in range(0, len(contexts), 4):
        path = destination / "c3" / f"{offset:04}.json"
        if not path.is_file():
            write_json(path, evaluate_decisions(engine, items, contexts[offset:offset + 4]))
        batch = read(path)
        totals["decisions"] += len(batch["events"])
        for field in totals.keys() - {"decisions"}:
            totals[field] += batch[field]
        for event in batch["events"]:
            actions.extend((call, advantage) for call, advantage in
                           zip(event["alternatives"], event["advantages"], strict=True) if call["completion_ids"])
    return actions, totals
