"""P-2 engine ablations and context-length scaling."""
import argparse
from dataclasses import replace
from statistics import median

from .derived_setup import read
from .episodes import Settings
from .pilot_seed import PLAN, dev
from .runtime import MODELS, ROOT, SEED, guarded, write_json
from .smoke import TASK_CONTEXT, collect, qualified_engine
from .speed_probes import MODEL_PROBE_WORKER, card_constants, fanout, model_constants, single_stream
from .speed_smoke import speed_auxiliary, warm
from .tasks import stable_seed

ROOT_SPEED = ROOT / "results/pilot/speed"
COUNTS = (1, 2, 4, 8, 16, 32, 64)
CONTEXTS = (1024, 4096, 16384)
STRUCTURES = ("I2", "I3", "I4", "I5")
ENGINES = ("E0", "E1", "E2", "E3", "E4")


def shared_board(engine, problem, length):
    facts = "\n\n".join(problem.evidence)
    ids = engine.tokenizer.encode(facts, add_special_tokens=False)
    text = engine.tokenizer.decode((ids * (length // len(ids) + 1))[:length])
    return [(1, 0, text)]


def speed_summary(paths, compare_cache=None):
    runs = [read(path) for path in paths]
    stack = runs[0]["inference_stack"]
    assert all(run["inference_stack"] == stack for run in runs)
    if compare_cache is not None:
        assert stack["enable_prefix_caching"] == compare_cache
    rates = [run["summary"]["tokens_per_second"] for run in runs]
    return {"median_tok_s": median(rates), "min_tok_s": min(rates), "max_tok_s": max(rates),
            "repeats_tok_s": rates, "inference_stack": stack,
            "sources": [str(path.relative_to(ROOT)) for path in paths],
            "prompt_tokens": [run["summary"]["prompt_tokens"] for run in runs],
            "cached_prompt_tokens": [run["summary"]["cached_prompt_tokens"] for run in runs],
            "completion_tokens": [run["summary"]["completion_tokens"] for run in runs]}


def scaling_bounds(n, context, card, model):
    kv_bytes = sum(row["bytes_per_token"] * min(context, row["sliding_window"] or context)
                   for row in model["kv_layers"])
    total = (model["parameters"], model["weight_bytes"])
    cases = {"total": total}
    if "nominal_active_parameters" in model:
        cases["active"] = model["nominal_active_parameters"], model["nominal_active_weight_bytes"]
    bounds = {}
    for key, (params, weights) in cases.items():
        bandwidth = n * card["median_B"] / (weights + n * kv_bytes)
        compute = card["median_F"] / (2 * params)
        bounds[key] = {"bandwidth_tokens_per_second": bandwidth, "compute_tokens_per_second": compute,
                       "roof_tokens_per_second": min(bandwidth, compute), "kv_bytes_at_context": kv_bytes,
                       "weight_bytes": weights, "parameters": params}
    return bounds


def scale(model, dataset, caps):
    directory = ROOT_SPEED / model
    problem = dev(dataset)[0]
    bare = replace(problem, evidence=(), supporting=())
    constants_path = directory / "model_constants.json"
    measure_constants = not constants_path.is_file()
    engine = qualified_engine(model, prefix_cache=True, max_context=24576,
                              worker_extension_cls=MODEL_PROBE_WORKER if measure_constants else "")
    try:
        warm(engine, model, True)
        write_json(directory / "scaling_load.json", {"load_seconds": engine.load_seconds, "inference_stack": engine.stack})
        if measure_constants:
            write_json(constants_path, model_constants(engine))
        decode_path = directory / "single_stream_1k.json"
        if not decode_path.is_file():
            write_json(decode_path, single_stream(engine, problem))
        for n in COUNTS:
            fanout_path = directory / f"fanout_n{n}.json"
            if not fanout_path.is_file():
                engine.prime_shared_prefixes = False
                write_json(fanout_path, fanout(engine, problem, n))
            mode = read(fanout_path)["selected"]
            engine.prime_shared_prefixes = mode == "primed"
            for length in CONTEXTS:
                board = shared_board(engine, problem, length)
                for repeat in range(3):
                    out = directory / "scaling" / f"n{n}_l{length}_r{repeat}.json"
                    if out.is_file():
                        continue
                    assert engine.reset_cache()
                    settings = Settings("I5", agents=n, rounds=2, post_cap=caps["post_cap"], final_cap=caps["final_cap"],
                                        engine="E4", seed=stable_seed(SEED, "P-2 scaling", length, repeat))
                    collect(engine, [bare], settings, out, measure_auxiliary=speed_auxiliary,
                            board_prefixes=(1, [board]))
    finally:
        engine.close()
    card_path = ROOT_SPEED / "card_constants.json"
    card_constants(card_path)
    card, constants = read(card_path), read(constants_path)
    cells = []
    for length in CONTEXTS:
        denominator = None
        for n in COUNTS:
            paths = [directory / "scaling" / f"n{n}_l{length}_r{r}.json" for r in range(3)]
            cell = speed_summary(paths, compare_cache=True)
            if n == 1:
                denominator = cell["repeats_tok_s"]
            ratios = [a / b for a, b in zip(cell["repeats_tok_s"], denominator, strict=True)]
            actual = median(call["prompt_tokens"] for path in paths for episode in read(path)["episodes"]
                            for call in episode["calls"] if call["action"].startswith("post:"))
            bounds = scaling_bounds(n, actual, card, constants)
            cell.update(agents=n, requested_board_tokens=length, actual_prompt_tokens=actual,
                        fanout_mode=read(directory / f"fanout_n{n}.json")["selected"], bounds=bounds,
                        speedup={"median": median(ratios), "min": min(ratios), "max": max(ratios), "repeats": ratios},
                        fraction_of_roof={k: cell["median_tok_s"] / v["roof_tokens_per_second"]
                                          for k, v in bounds.items()})
            cells.append(cell)
    write_json(directory / "scaling_summary.json", {"model": model, "dataset": dataset, "cells": cells})


def ladder(model, dataset, caps, arm, config):
    directory = ROOT_SPEED / model
    problems = dev(dataset)[:64]
    prefix_cache = config in ("E2", "E3", "E4")
    if arm == "I5":
        post_cap, final_cap = caps["post_cap"], caps["final_cap"]
    else:
        post_cap, final_cap = (caps["baselines"][arm][name] for name in ("post_cap", "final_cap"))
    engine = qualified_engine(model, prefix_cache=prefix_cache, max_context=TASK_CONTEXT["T1"])
    try:
        warm(engine, model, prefix_cache)
        if config in ("E3", "E4"):
            engine.prime_shared_prefixes = read(directory / "fanout_n8.json")["selected"] == "primed"
        paths = []
        for repeat in range(3):
            out = directory / "ladder" / f"{arm}_{config}_r{repeat}.json"
            paths.append(out)
            if out.is_file():
                continue
            if prefix_cache:
                assert engine.reset_cache()
            settings = Settings(arm, agents=8, post_cap=post_cap, final_cap=final_cap, placement=caps["placement"],
                                engine=config, seed=stable_seed(SEED, "P-2 ladder", repeat))
            collect(engine, problems, settings, out, measure_auxiliary=speed_auxiliary if config == "E4" else None)
        write_json(directory / "ladder" / f"{arm}_{config}_summary.json",
                   {"model": model, "dataset": dataset, "structure": arm, "engine": config,
                    "load_seconds": engine.load_seconds, **speed_summary(paths, compare_cache=prefix_cache)})
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--structure", choices=STRUCTURES)
    parser.add_argument("--engine", choices=ENGINES)
    args = parser.parse_args()
    caps = read(PLAN / "caps" / f"{args.model}.json")["T1"]
    if args.structure is None and args.engine is None:
        scale(args.model, caps["dataset"], caps)
    elif args.structure and args.engine and (args.structure == "I5" or args.engine in ("E0", "E1", "E2")):
        ladder(args.model, caps["dataset"], caps, args.structure, args.engine)
    else:
        parser.error("Provide a registered structure and engine combination, or neither for S(N)")


if __name__ == "__main__":
    guarded(main)
