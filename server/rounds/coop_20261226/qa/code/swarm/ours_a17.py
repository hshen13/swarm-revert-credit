"""Amendment 17 greedy relay continuations and teacher-forced branch returns."""

import argparse
from dataclasses import replace
from math import exp, isfinite
from shutil import rmtree
from statistics import mean
from time import monotonic

from .ours_a13 import QWEN, TOKEN_FIELDS
from .ours_a13_relay import episode, is_answerer
from .ours_a16 import answerer_seeds, factual_cases, factual_options, replay_differences, run_branches
from .ours_v3 import compact, read, source
from .runtime import ROOT, guarded, write_json
from .tasks import stable_seed

OUT = ROOT / "results/train_a17"
CAP = 4 * 3600


def continue_board(item, factual, wave, reader=None, forced=None):
    # A53 retains the saved decisions before the edit. Reader writes at the
    # edited wave are rechecked together before any new request is sent.
    saved = factual["waves"][wave - 1]
    prefix_end = wave if reader is None and saved["readers"] else wave - 1
    edited = None
    if reader is not None:
        edited = {**saved, "readers": [
            {**write, "call": forced if forced is not None else {**write["call"], "text": "NONE"}}
            if write["reader"] == reader else write for write in saved["readers"]
        ]}
    options = {**factual_options(factual), "factual_prefix": factual["waves"][:prefix_end],
               "edited_wave": edited, "answerer_seed": answerer_seeds(factual)}
    runtime = episode(item, factual["width"], ordinal=factual["replicate"], **options)
    calls, last_answerer = [], None
    queries = next(runtime)
    while True:
        queries = [replace(query, temperature=0.0) for query in queries]
        if is_answerer(queries[0]):
            last_answerer = queries[0]
        responses = yield queries
        calls.extend(compact(call) for call in responses)
        try:
            queries = runtime.send(responses)
        except StopIteration as finished:
            assert last_answerer is not None
            return finished.value, last_answerer, calls


def alias_requests(engine, prompt, aliases):
    prefix = engine.input_ids(prompt)
    suffixes = dict.fromkeys(tuple(engine.tokenizer.encode(f"ANSWER: {alias}", add_special_tokens=False))
                             for alias in aliases)
    assert suffixes and all(suffixes)
    return [replace(prompt, action=f"{prompt.action}:alias:{index}",
                    seed=stable_seed(prompt.seed, "alias", index), cap=1,
                    input_ids=[*prefix, *suffix], prompt_score_tokens=len(suffix))
            for index, suffix in enumerate(suffixes)]


def alias_probability(calls):
    logp = max(call["prompt_suffix_log_likelihood"] for call in calls)
    assert isfinite(logp) and logp <= 0
    return exp(logp)


def score_alias_requests(engine, requests):
    for batch in alias_request_batches(engine, requests):
        yield from engine.generate(batch)


def alias_request_batches(engine, requests):
    # Bound scoring submissions by the engine's token and sequence limits.
    token_limit = engine.stack["max_num_batched_tokens"]
    sequence_limit = engine.stack["max_num_seqs"]
    batch, tokens = [], 0
    for request in requests:
        size = len(request.input_ids) + request.cap
        if batch and (len(batch) >= sequence_limit or tokens + size > token_limit):
            yield batch
            batch, tokens = [], 0
        batch.append(request)
        tokens += size
    if batch:
        yield batch


def evaluate_boards(engine, cases):
    """Run the rollout policies on the board before using gold in a scoring-only request."""
    start = monotonic()
    continued = run_branches(engine, {key: continue_board(*case) for key, case in cases.items()})
    requests = {
        key: alias_requests(engine, prompt, cases[key][0].answers)
        for key, (_, prompt, _) in continued.items()
    }
    scores = score_alias_requests(engine, (request for group in requests.values() for request in group))
    results = {}
    for key, (row, _, calls) in continued.items():
        alias_calls = [next(scores) for _ in requests[key]]
        results[key] = {"return": alias_probability(alias_calls), "row": row,
                        "calls": [*calls, *({**compact(call), "prompt_suffix_log_likelihood":
                                           call["prompt_suffix_log_likelihood"]} for call in alias_calls)],
                        "alias_calls": len(alias_calls)}
    return results, monotonic() - start


def evaluate_edits(engine, branches, events):
    cases, factual_keys = {}, {}
    for key, (item, row, wave, reader, forced) in branches.items():
        factual_key = (row["episode"], wave)
        factual_keys[key] = factual_key
        cases.setdefault(factual_key, (item, row, wave))
        cases[key] = item, row, wave, reader, forced
    if not cases:
        return {"evaluator": {"evaluator_boards": 0, "evaluator_calls": 0, "evaluator_gpu_seconds": 0.0}}
    results, seconds = evaluate_boards(engine, cases)
    for key, (_, _, wave, reader, _) in branches.items():
        factual, edited = results[factual_keys[key]], results[key]
        events[key]["factual_return"] = factual["return"]
        events[key]["replay"] = {
            "return": edited["return"], "calls": edited["calls"],
            "differences": replay_differences(factual["row"], edited["row"], wave, reader),
        }
    factual_evals = [{k: v for k, v in results[key].items() if k != "row"}
                     | {"episode": key[0], "wave": key[1]} for key in dict.fromkeys(factual_keys.values())]
    calls = [call for result in results.values() for call in result["calls"]]
    return {"factual_evals": factual_evals,
            "evaluator": {"evaluator_boards": len(results), "evaluator_calls": len(calls),
                          "evaluator_alias_calls": sum(result["alias_calls"] for result in results.values()),
                          "evaluator_gpu_seconds": seconds,
                          **{f"evaluator_{key}": sum(call[key] for call in calls) for key in TOKEN_FIELDS}}}


def gate_measurement(engine, cases):
    evaluations, removals, support = {}, {}, {}
    for item, row in cases:
        hands = item.policy_input().policy_evidence_indices(row["share_count"])
        for wave in row["waves"]:
            key = row["problem"], wave["wave"]
            evaluations[key] = item, row, wave["wave"]
            for write in wave["readers"]:
                if write["posted"]:
                    reader = write["reader"]
                    target = (*key, reader)
                    removals[target] = item, row, wave["wave"], reader
                    support[target] = bool(set(hands[reader]).intersection(item.supporting))
    first, s1 = evaluate_boards(engine, evaluations)
    second, s2 = evaluate_boards(engine, dict(reversed(list(evaluations.items()))))
    removed, s3 = evaluate_boards(engine, removals) if removals else ({}, 0.0)
    pairs = [{"problem": key[0], "wave": key[1], "first": first[key]["return"], "second": second[key]["return"],
              "absolute_difference": abs(first[key]["return"] - second[key]["return"])}
             for key in evaluations]
    removal_rows = [{"problem": key[0], "wave": key[1], "reader": key[2], "supporting": support[key],
                     "difference": first[key[:2]]["return"] - result["return"]}
                    for key, result in removed.items()]
    groups = {}
    for name, holds_support in (("supporting", True), ("other", False)):
        values = [row["difference"] for row in removal_rows if row["supporting"] == holds_support]
        groups[name] = {"count": len(values), "mean": mean(values) if values else None}
    count = sum(pair["absolute_difference"] > 0.01 for pair in pairs)
    calls = [call for result in (*first.values(), *second.values(), *removed.values()) for call in result["calls"]]
    return {"passed": count * 20 <= len(pairs), "over_threshold": count, "pair_count": len(pairs),
            "pairs": pairs, "removals": removal_rows, "removal_delta": groups, "calls": calls,
            "gpu_seconds": s1 + s2 + s3, "wall_seconds": s1 + s2 + s3,
            "inference_stack": engine.stack, **{key: sum(call[key] for call in calls) for key in TOKEN_FIELDS}}


def gate_check(engine):
    from .ours_a12 import select_adapter
    from .ours_a42 import qwen_serving_adapter

    # Preserve the gates recorded with asynchronous engine scheduling.
    target = OUT / QWEN / "gate_sync.json"
    if target.is_file():
        return read(target)["passed"]
    adapter = ROOT / "adapters/train_a15" / QWEN / "P/update_8"
    export = qwen_serving_adapter(adapter)
    try:
        select_adapter(engine, export, 8)
        cases = factual_cases()
        result = gate_measurement(engine, [(item, read(path)) for item, path in cases])
        result["inputs"] = [*(source(path) for _, path in cases), source(adapter / "adapter_model.safetensors")]
        write_json(target, result)
        print(f"Amendment 17 gate {'passed' if result['passed'] else 'failed'}: "
              f"{result['over_threshold']}/{result['pair_count']} above 0.01.", flush=True)
        return result["passed"]
    finally:
        select_adapter(engine, None, 0)
        if export.is_dir():
            rmtree(export)


def main():
    from .ours_a12 import budget_used

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("remaining",))
    parser.parse_args()
    print(max(0, CAP - budget_used(QWEN) - 16))


if __name__ == "__main__":
    guarded(main)
