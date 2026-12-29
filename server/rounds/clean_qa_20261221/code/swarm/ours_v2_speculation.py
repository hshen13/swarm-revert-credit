"""Compare ordinary and prompt-lookup speculative decoding for fixed I6 merges."""
import argparse

from .derived_setup import read
from .engine import Request
from .ours_v2 import OUT, WIDTH
from .runtime import SEED, guarded, write_json
from .smoke import qualified_engine
from .tasks import stable_seed

SETTINGS = {"method": "ngram", "num_speculative_tokens": 5,
            "prompt_lookup_min": 2, "prompt_lookup_max": 5}


def replay(base, mode):
    path = OUT / "speculation" / f"{mode}.json"
    if path.is_file():
        return
    source = OUT / "protocol" / base / f"musique/b{WIDTH}/repeat0.json"
    initial = read(source)
    prompts = [row["phases"]["merge"][0] for row in initial["rows"]]
    engine = qualified_engine(base, prefix_cache=True, max_context=40960,
                              speculative_config=SETTINGS if mode == "on" else None)
    try:
        rows = []
        for repeat in range(3):
            assert engine.reset_cache()
            calls = engine.generate([
                Request(original["problem"], f"I6:M7:{repeat}:{original['problem']}", "merge", "",
                        original["seed"] if repeat == 0 else stable_seed(SEED, original["seed"], "M7", repeat),
                        original["cap"], temperature=original["temperature"], input_ids=original["prompt_ids"])
                for original in prompts
            ])
            seconds = max(call["end"] for call in calls) - min(call["start"] for call in calls)
            rows.append({"repeat": repeat, "calls": calls, "seconds": seconds,
                         "tokens": sum(call["completion_tokens"] for call in calls)})
        write_json(path, {"source": str(source.relative_to(OUT)), "stack": engine.stack,
                          "load_seconds": engine.load_seconds, "repeats": rows})
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", choices=("qwen35_9b",))
    parser.add_argument("mode", choices=("off", "on"))
    args = parser.parse_args()
    replay(args.base, args.mode)


if __name__ == "__main__":
    guarded(main)
