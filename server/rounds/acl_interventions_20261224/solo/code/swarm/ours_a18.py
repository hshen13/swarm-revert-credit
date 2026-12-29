"""Amendment 18 diagnostics and evaluation time constraint for arm F."""

from dataclasses import replace
from shutil import rmtree
from statistics import mean, pstdev
from time import monotonic

from .ours_a13 import QWEN, TOKEN_FIELDS, row_file
from .ours_a16 import OUT as A16, factual_cases
from .ours_a17 import alias_probability, alias_requests, evaluate_boards, score_alias_requests
from .ours_v3 import compact, read, source
from .ours_v4 import VALUE_PROMPTS, answer_request, contains
from .ours_v4_stage_a import ANNOTATION, annotations
from .runtime import ROOT, guarded, write_json

OUT = ROOT / "results/train_a18"
CAP = 4 * 3600
TASK_SECONDS_LIMIT = 1.64
TIME_STOP = 18


def rollout_timing(rollout):
    seconds = mean(row["seconds"] for row in rollout["rows"])
    return {"mean_task_seconds": seconds,
            "amortized_task_seconds": rollout["wall_seconds"] / len(rollout["rows"]),
            "lambda": 0.0}


def log_rollout_timing(timing):
    seconds = timing["mean_task_seconds"]
    print(f"Arm F training rollout mean {seconds:.3f} s/task "
          f"(amortized {timing['amortized_task_seconds']:.3f} s/task, lambda=0).", flush=True)


def evaluation_timing(summary):
    seconds = summary["timing"]["task"]["mean"]
    return {"mean_task_seconds": seconds, "time_limit_exceeded": seconds > TASK_SECONDS_LIMIT}


def stop_after_evaluation(summary, step):
    timing = evaluation_timing(summary)
    seconds = timing["mean_task_seconds"]
    print(f"Arm F update {step} ungated evaluation mean {seconds:.3f} s/task.", flush=True)
    if timing["time_limit_exceeded"]:
        print(f"Arm F exceeds {TASK_SECONDS_LIMIT:.2f} s/task. Stopping after evaluation {step}.", flush=True)
        raise SystemExit(TIME_STOP)


def repeatability(engine, cases):
    boards = {(item.id, wave["wave"]): (item, row, wave["wave"])
              for item, row in cases for wave in row["waves"]}
    first, s1 = evaluate_boards(engine, boards)
    second, s2 = evaluate_boards(engine, dict(reversed(list(boards.items()))))
    pairs = [{"problem": key[0], "wave": key[1], "first": first[key]["return"], "second": second[key]["return"]}
             for key in boards]
    calls = [call for group in (first, second) for row in group.values() for call in row["calls"]]
    return {"pairs": pairs, "difference_sd": pstdev(pair["first"] - pair["second"] for pair in pairs),
            "calls": calls, "gpu_seconds": s1 + s2, "wall_seconds": s1 + s2,
            **{key: sum(call[key] for call in calls) for key in TOKEN_FIELDS}}


def last_hop_in_card_text(row, last_hop):
    return any(contains(alias, card[field])
               for card in row["waves"][-1]["board"] for field in ("key", "value", "sentence")
               for alias in last_hop["aliases"])


def score_final_boards(engine, cases, *, adapter):
    started = monotonic()
    groups = []
    for item, row in cases:
        wave = row["waves"][-1]
        assert wave["answerer"] and not wave["readers"] and wave["board"] == wave["board_before"]
        prompt = answer_request(item.policy_input(), row["episode"], wave["wave"], wave["board"],
                                wave["final_answerer"], VALUE_PROMPTS, prime=True)
        groups.append(alias_requests(engine, replace(prompt, adapter=adapter, temperature=0.0), item.answers))
    results = score_alias_requests(engine, (request for group in groups for request in group))
    scores = []
    for (item, _), group in zip(cases, groups, strict=True):
        calls = [next(results) for _ in group]
        scores.append({"problem": item.id, "probability": alias_probability(calls),
                       "calls": [{**compact(call), "prompt_suffix_log_likelihood": call["prompt_suffix_log_likelihood"]}
                                 for call in calls]})
    seconds = monotonic() - started
    return {"scores": scores, "gpu_seconds": seconds, "wall_seconds": seconds,
            **{key: sum(call[key] for row in scores for call in row["calls"]) for key in TOKEN_FIELDS}}


def diagnostics(engine):
    from .ours_a12 import select_adapter
    from .ours_a42 import qwen_serving_adapter
    from .ours_v4_train import problems

    dest = OUT / QWEN
    for name, run, arm in (("repeatability", "train_a15", "P"), ("final_boards", "train_a16", "B")):
        path = dest / f"{name}.json"
        if path.is_file():
            continue
        adapter = ROOT / "adapters" / run / QWEN / arm / "update_8"
        export = qwen_serving_adapter(adapter)
        inputs = [source(adapter / filename) for filename in ("adapter_model.safetensors", "adapter_config.json")]
        try:
            if arm == "P":
                cases = factual_cases()
                select_adapter(engine, export, 8)
                result = repeatability(engine, [(item, read(row)) for item, row in cases])
                print(f"Arm F repeated factual evaluation SD: {result['difference_sd']:.6f}.", flush=True)
            else:
                directory = A16 / QWEN / "B/evaluation_8/ungated"
                cases = [(item, row_file(directory, item)) for item in problems()]
                rows = [(item, read(row)) for item, row in cases]
                gold = dict(annotations({item.id for item, _ in cases}))
                select_adapter(engine, None, 0)
                base = score_final_boards(engine, rows, adapter=False)
                select_adapter(engine, export, 8)
                adapted = score_final_boards(engine, rows, adapter=True)
                result = {"base": base, "adapter": adapted, "last_hop_text": {
                    item.id: last_hop_in_card_text(row, gold[item.id][-1]) for item, row in rows}}
                inputs.append(source(ANNOTATION))
            write_json(path, {**result, "inference_stack": engine.stack,
                              "inputs": [*inputs, *(source(row) for _, row in cases)]})
        finally:
            select_adapter(engine, None, 0)
            rmtree(export, ignore_errors=True)


def main():
    from .ours_a12 import budget_used

    print(max(0, CAP - budget_used(QWEN) - 16))


if __name__ == "__main__":
    guarded(main)
