# -*- coding: utf-8 -*-
"""Read-only CPU measurements for the speed chapter.  Aggregates only.

 A30  where the time of a wave goes, first wave against later waves; the answerer call; what a card is made of;
      how runs end and what failed runs cost (development items, width 16, both models)
"""
from statistics import mean, median

from swarm.ours_v3 import CELLS, OUT as SMOKE, problems, read


def a30(base, rows):
    first = {"wave 1": [], "later": []}
    dec = {"wave 1": [], "later": []}
    longest = {"wave 1": [], "later": []}
    total = {"wave 1": [], "later": []}
    uncached = {"wave 1": [], "later": []}
    whole = {"wave 1": [], "later": []}
    a_wall, a_first, a_tok, a_dec, a_prompt = [], [], [], [], []
    a_kind = {"with a reader wave, answered": [], "with a reader wave, did not answer": [], "alone (after the last reader wave)": []}
    asked = answered = 0
    asked_by_wave, answered_by_wave = {}, {}
    quote_share, card_tokens, none_tokens = [], [], []
    waves_run, secs_right, secs_wrong, full_runs, full_right = [], [], [], 0, 0
    for row in rows:
        n_reader_waves = 0
        for wave in row["waves"]:
            calls = [w["call"] for w in wave["readers"]]
            key = "wave 1" if wave["wave"] == 1 else "later"
            if calls:
                n_reader_waves += 1
                t0 = min(c["sequence_start"] for c in calls)
                f0 = min(c["first_token_time"] for c in calls)
                l0 = max(c["last_token_time"] for c in calls)
                first[key].append(f0 - t0)
                dec[key].append(l0 - f0)
                whole[key].append(l0 - t0)
                ls = [c["completion_tokens"] for c in calls]
                longest[key].append(max(ls))
                total[key].append(sum(ls))
                uncached[key].append(sum(c["prompt_tokens"] - c["cached_prompt_tokens"] for c in calls))
                for w in wave["readers"]:
                    if w["check"] == "posted":
                        a, q = len(w["card"]["answer"]), len(w["card"]["quote"])
                        quote_share.append(q / max(1, a + q))
                        card_tokens.append(w["call"]["completion_tokens"])
                    elif w["check"] == "none":
                        none_tokens.append(w["call"]["completion_tokens"])
            ans = wave["answerer"]
            if ans:
                asked += 1
                asked_by_wave[wave["wave"]] = asked_by_wave.get(wave["wave"], 0) + 1
                stopped = wave is row["waves"][-1]
                answered += stopped
                answered_by_wave[wave["wave"]] = answered_by_wave.get(wave["wave"], 0) + stopped
                a_wall.append(ans["wall_seconds"])
                kind = "alone (after the last reader wave)" if not calls else (
                    "with a reader wave, answered" if stopped else "with a reader wave, did not answer")
                a_kind[kind].append(ans["wall_seconds"])
                a_tok.append(ans["completion_tokens"])
                a_prompt.append(ans["prompt_tokens"])
                if ans.get("first_token_time") is not None:
                    a_first.append(ans["first_token_time"] - ans["sequence_start"])
                    a_dec.append(ans["last_token_time"] - ans["first_token_time"])
        waves_run.append(n_reader_waves)
        (secs_right if row["em"] else secs_wrong).append(row["seconds"])
        if n_reader_waves >= 4:
            full_runs += 1
            full_right += int(row["em"])
    print(f"   {base} B=16")
    for key in ("wave 1", "later"):
        print(f"        reader {key:<6}: waves {len(first[key]):>3}; before the first token {mean(first[key]):.3f} s; decoding {mean(dec[key]):.3f} s; "
              f"whole {mean(whole[key]):.3f} s; longest output {mean(longest[key]):.1f} tokens; all outputs {mean(total[key]):.0f} tokens; "
              f"prompt tokens not served from cache {mean(uncached[key]):.0f}")
    print(f"        answerer: calls {len(a_wall)} ({len(a_wall) / len(rows):.2f} per task); wall {mean(a_wall):.3f} s (median {median(a_wall):.3f}); "
          f"before its first token {mean(a_first):.3f} s; decoding {mean(a_dec):.3f} s; output {mean(a_tok):.1f} tokens; prompt {mean(a_prompt):.0f} tokens")
    print("        answerer wall by situation: " + "; ".join(f"{k}: n={len(v)}, mean {mean(v):.3f} s" for k, v in a_kind.items() if v))
    print("        answerer gave the final answer when asked: " + ", ".join(
        f"wave {w}: {answered_by_wave[w]}/{asked_by_wave[w]}" for w in sorted(asked_by_wave)) + f"; all {answered}/{asked}")
    print(f"        posted card: output tokens median {median(card_tokens):.0f}; share of its characters that is the quote, mean {mean(quote_share):.2f}; "
          f"an output that says NONE: tokens median {median(none_tokens) if none_tokens else float('nan'):.0f}")
    print(f"        reader waves per task mean {mean(waves_run):.2f}; runs with all 4 reader waves {full_runs}, of which answered right {full_right}; "
          f"task seconds mean: right {mean(secs_right):.3f} (n={len(secs_right)}), wrong {mean(secs_wrong):.3f} (n={len(secs_wrong)})")


def one_agent(base, items):
    for name in ("no_thinking", "default"):
        first, wall, prompt = [], [], []
        for item in items:
            path = SMOKE / base / name / f"{item.id.replace(':', '_')}.json"
            if path.is_file():
                c = read(path)["call"]
                first.append(c["first_token_time"] - c["sequence_start"])
                wall.append(c["wall_seconds"])
                prompt.append(c["prompt_tokens"])
        print(f"        one agent {name:<12}: before the first token {mean(first):.3f} s (median {median(first):.3f}); prompt {mean(prompt):.0f} tokens; "
              f"task seconds mean {mean(wall):.3f}, median {median(wall):.3f}")


def main():
    items = problems()
    print("A30  where the time goes")
    for base in CELLS:
        rows = [read(SMOKE / base / "b16" / f"{item.id.replace(':', '_')}.json") for item in items]
        a30(base, rows)
        one_agent(base, items)


if __name__ == "__main__":
    main()
