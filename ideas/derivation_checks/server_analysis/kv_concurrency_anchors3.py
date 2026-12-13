# -*- coding: utf-8 -*-
"""Read-only CPU measurements, part 3.  Aggregates only.

 A23  token speed while decoding: all reader tokens of a wave / decode time of the wave, against one agent
 A24  where the seconds of a task go at each width (means over the 50 development items)
 A25  tokens written per task: swarm (readers in used waves, readers in discarded waves, answerer) against one agent
"""
from statistics import mean, median

from swarm.ours_v3 import CELLS, OUT as SMOKE, problems, read


def a23(base, width, rows):
    tok = sec = 0.0
    for row in rows:
        for wave in row["waves"]:
            calls = [w["call"] for w in wave["readers"]]
            if len(calls) < 2:
                continue
            tok += sum(c["completion_tokens"] - 1 for c in calls)
            sec += max(c["last_token_time"] for c in calls) - min(c["first_token_time"] for c in calls)
    return tok / sec


def one_agent(base, name, items):
    tok = sec = 0.0
    walls = []
    for item in items:
        path = SMOKE / base / name / f"{item.id.replace(':', '_')}.json"
        if not path.is_file():
            continue
        c = read(path)["call"]
        if c["completion_tokens"] >= 2:
            tok += c["completion_tokens"] - 1
            sec += c["last_token_time"] - c["first_token_time"]
        walls.append(c["wall_seconds"])
    return (tok / sec if sec else float("nan")), mean(walls), median(walls)


def a24(base, width, rows):
    total, first, dec1, later, ans, nw = [], [], [], [], [], []
    for row in rows:
        total.append(row["seconds"])
        w1 = row["waves"][0]
        calls = [w["call"] for w in w1["readers"]]
        t0 = min(c["sequence_start"] for c in calls)
        f0 = min(c["first_token_time"] for c in calls)
        l0 = max(c["last_token_time"] for c in calls)
        first.append(f0 - t0)
        dec1.append(l0 - f0)
        a = sum(w["answerer"]["wall_seconds"] for w in row["waves"] if w["answerer"])
        ans.append(a)
        later.append(row["seconds"] - (l0 - t0))
        nw.append(len(row["waves"]))
    print(f"   {base} B={width:<2}: task seconds mean {mean(total):.3f} (median {median(total):.3f}) = wave 1 before first token {mean(first):.3f}"
          f" + wave 1 decoding {mean(dec1):.3f} + everything after wave 1 {mean(later):.3f};  answerer calls sum {mean(ans):.3f}; waves saved per task {mean(nw):.2f}")


def main():
    items = problems()
    dev = {(base, width): [read(SMOKE / base / f"b{width}" / f"{item.id.replace(':', '_')}.json") for item in items]
           for base, widths in CELLS.items() for width in widths}
    print("A23  token speed while decoding")
    for base in CELLS:
        ref = {name: one_agent(base, name, items) for name in ("no_thinking", "default", "long_thinking")}
        print(f"   {base}: one agent decoding tokens/s  " + ", ".join(f"{k} {v[0]:.1f}" for k, v in ref.items())
              + ";  task seconds mean (median)  " + ", ".join(f"{k} {v[1]:.3f} ({v[2]:.3f})" for k, v in ref.items()))
        for width in CELLS[base]:
            s = a23(base, width, dev[base, width])
            print(f"        swarm B={width:<2}: {s:.1f} tokens/s while decoding = {s / ref['default'][0]:.2f} x one agent (default)")
    print("A24  where the seconds of a task go")
    for (base, width), rows in dev.items():
        a24(base, width, rows)
    print("A25  tokens written per task")
    a25(items, dev)


def a25(items, dev):
    for base in CELLS:
        for name in ("no_thinking", "default", "long_thinking"):
            toks = []
            for item in items:
                path = SMOKE / base / name / f"{item.id.replace(':', '_')}.json"
                if path.is_file():
                    toks.append(read(path)["call"]["completion_tokens"])
            print(f"   {base} one agent {name:<13}: completion tokens per task mean {mean(toks):.1f}, median {median(toks):.0f}")
        for width in CELLS[base]:
            used, lost, ans = [], [], []
            for row in dev[base, width]:
                u = d = a = 0
                for wave in row["waves"]:
                    for w in wave["readers"]:
                        if w["used"]:
                            u += w["call"]["completion_tokens"]
                        else:
                            d += w["call"]["completion_tokens"]
                    if wave["answerer"]:
                        a += wave["answerer"]["completion_tokens"]
                used.append(u)
                lost.append(d)
                ans.append(a)
            tot = [x + y + z for x, y, z in zip(used, lost, ans)]
            print(f"   {base} swarm B={width:<2}: tokens per task mean {mean(tot):.1f} (median {median(tot):.0f}) = readers in used waves {mean(used):.1f}"
                  f" + readers in discarded waves {mean(lost):.1f} + answerer {mean(ans):.1f}")


if __name__ == "__main__":
    main()
