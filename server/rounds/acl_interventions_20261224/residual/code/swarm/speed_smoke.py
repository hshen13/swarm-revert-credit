"""Stage 0 engine configurations on a fixed development workload."""
import argparse
from dataclasses import replace
import json
from statistics import median

from .credit import Post, counterfactuals, judge_posts
from .engine import Request
from .episodes import Settings
from .runtime import MODELS, ROOT, SEED, guarded, write_json
from .scoring import canonical
from .smoke import collect, problems_for, qualified_engine
from .speed_probes import MODEL_PROBE_WORKER, card_constants, fanout, model_constants, single_stream
from .tasks import stable_seed

OUT = ROOT / "results/smoke/speed"


def speed_auxiliary(engine, episodes, by_id):
    posts = []
    for episode in episodes:
        generated = [p for p in episode.posts if p[:2] in episode.post_tokens]
        round_index, agent, _ = generated[stable_seed(SEED, episode.key, "speed-post") % len(generated)]
        posts.append(Post(by_id[episode.task.id], episode, round_index, agent))

    seed = episodes[0].settings.seed
    credit = {}

    def combined_dispatch(requests):
        judges = []
        credit.update(counterfactuals(engine, posts, 1, seed, auxiliary=(requests, judges), include_removal=False))
        return judges

    grades, judges = judge_posts(engine, posts, seed, roots=("U1",), dispatch=combined_dispatch, shared_first=True)
    continuations = [row for post in credit.values() for branch in ("with", "substitute")
                     for row in post[branch]]
    calls = judges + [call for row in continuations for call in row["calls"]]
    return {"rubric": "U1", "K": 1, "judge_calls": judges, "grades": grades, "counterfactuals": credit}, calls


def warm(engine, key, prefix):
    engine.generate([Request("warmup", "warmup", "warmup", "What is two plus two?",
                             stable_seed(SEED, key, prefix, "warmup"), 16)], temperature=0)


def run_speed(key, dataset, part2=False):
    assert (ROOT / "results/preflight" / f"{key}.json").is_file()
    caps_model = "qwen35_9b" if part2 else key
    caps = json.loads((ROOT / "plan/smoke_caps" / caps_model / f"{dataset}.json").read_text())
    problems = problems_for(dataset, 8)
    directory = (ROOT / "results/smoke_part2/speed" if part2 else OUT) / key
    phases = ((False, ("E1",)), (True, ("E4",))) if part2 else ((False, ("E0", "E1")), (True, ("E2", "E3", "E4")))
    for prefix, configs in phases:
        if not prefix and all((directory / f"{cfg}_n{count}_repeat{repeat}.json").is_file()
                              for cfg in configs for count in (1, 8) for repeat in range(3)):
            continue
        measure_constants = prefix and not (directory / "model_constants.json").is_file()
        engine = qualified_engine(key, prefix_cache=prefix, max_context=16384,
                                  worker_extension_cls=MODEL_PROBE_WORKER if measure_constants else "")
        try:
            warm(engine, key, prefix)
            write_json(directory / f"load_prefix_{prefix}.json",
                       {"load_seconds": engine.load_seconds, "inference_stack": engine.stack})
            if measure_constants:
                write_json(directory / "model_constants.json", model_constants(engine))
            decode = directory / "single_stream_1k.json"
            if prefix and not decode.is_file():
                measurement = single_stream(engine, problems[0])
                if key == "gemma4_26b":
                    measurement["nominal_bf16_weight_bytes"] = {"active": 8_000_000_000, "total": 52_000_000_000}
                write_json(decode, measurement)
            for count in (1, 8):
                use_priming = False
                if prefix:
                    fanout_path = directory / f"fanout_n{count}.json"
                    if not fanout_path.is_file():
                        engine.prime_shared_prefixes = False
                        write_json(fanout_path, fanout(engine, problems[0], count))
                    use_priming = json.loads(fanout_path.read_text())["selected"] == "primed"
                for repeat in range(3):
                    base = Settings("I5", agents=count, post_cap=caps["swarm_post_cap"],
                                    final_cap=caps["swarm_final_cap"], seed=stable_seed(SEED, "speed", repeat))
                    for cfg in configs:
                        path = directory / f"{cfg}_n{count}_repeat{repeat}.json"
                        if path.is_file():
                            continue
                        if prefix:
                            assert engine.reset_cache()
                        engine.prime_shared_prefixes = use_priming and cfg in ("E3", "E4")
                        collect(engine, problems, replace(base, engine=cfg), path,
                                measure_auxiliary=speed_auxiliary if cfg == "E4" else None)
        finally:
            engine.close()
    card_constants(OUT / "card_constants.json")
    summarize(directory, dataset, problems[0].task, [cfg for _, configs in phases for cfg in configs])


def summarize(directory, dataset, task, configs):
    cells = []
    comparison_stack = None
    for count in (1, 8):
        fanout_result = json.loads((directory / f"fanout_n{count}.json").read_text())
        for cfg in configs:
            index = int(cfg[1:])
            rows = [json.loads((directory / f"{cfg}_n{count}_repeat{repeat}.json").read_text()) for repeat in range(3)]
            for row in rows:
                stack = row["inference_stack"].copy()
                assert stack.pop("enable_prefix_caching") == (index >= 2)
                if comparison_stack is None:
                    comparison_stack = stack
                assert stack == comparison_stack
            rates = [row["summary"]["tokens_per_second"] for row in rows]
            cell = {"configuration": cfg, "agents": count, "median_tok_s": median(rates),
                    "min_tok_s": min(rates), "max_tok_s": max(rates), "repeats_tok_s": rates,
                    "cached_prompt_tokens": [row["summary"]["cached_prompt_tokens"] for row in rows]}
            if cfg in ("E3", "E4"):
                cell["fanout_mode"] = fanout_result["selected"]
            if cfg == "E4" and "E0" in configs:
                e0 = [json.loads((directory / f"E0_n{count}_repeat{repeat}.json").read_text()) for repeat in range(3)]
                pairs = [(a, b) for first, last in zip(e0, rows, strict=True)
                         for a, b in zip(first["episodes"], last["episodes"], strict=True)]
                assert all(a["problem"] == b["problem"] for a, b in pairs)
                parsable = [(a["answer"], b["answer"]) for a, b in pairs if a["parsable"] and b["parsable"]]
                agrees = sum(canonical(a, task) == canonical(b, task) for a, b in parsable)
                cell["E0_E4_answer_agreement"] = {"agree": agrees, "both_parse": len(parsable), "pairs": len(pairs)}
            cells.append(cell)
    write_json(directory / "summary.json", {"dataset": dataset, "cells": cells})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("dataset", choices=("musique", "hotpot"))
    args = parser.parse_args()
    run_speed(args.model, args.dataset)


if __name__ == "__main__":
    guarded(main)
