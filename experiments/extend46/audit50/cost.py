"""CPU-only cost audit for committed trainer_union50 updates. Never print example data.

scored_boards counts the selected arm's logical boards, including P diagnostics.
alias_sequences, teacher_input and teacher_target charge the physical union once
per update, before padding. logical_* counts the arm projection with repetitions.
Use fit50/diagnose50.py with a tokenizer-verified report to bind prompts and edits.
"""
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

BACKEND = "trainer_union50"
MODE = {"F-CS": "D", "S": "H", "SHUFFLE": "H", "MATCH": "H",
        "R0": "P", "RD": "P", "F-GS": "G", "F-GP": "G"}
TOKENS = ("prompt_tokens", "completion_tokens", "cached_prompt_tokens")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path, pin=None):
    raw = path.read_bytes() if path.is_file() else gzip.decompress(Path(str(path) + ".gz").read_bytes())
    h = sha256(raw).hexdigest()
    check(pin is None or pin == h, "input digest mismatch: " + path.name)
    return json.loads(raw), h


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def charge_union(t, mode, sizes, g):
    stack = t["scorer_stack"]
    check(stack["backend"] == BACKEND and stack["generated_tokens"] == 0 and
          stack["policy"] == "current" and stack["temperature"] == 1 and
          stack["padding"] == "right" and stack["training"] is False and stack["no_grad"] is True and
          t["cached_prompt_tokens"] == t["load_seconds"] == 0, "wrong scorer")
    flat, index, batches = t["union_calls"], t["union_index"], t["microbatches"]
    check(flat and set(index) == set("DHPG") and
          digest([flat, index, batches]) == t["union_sha256"], "invalid scoring union")
    lengths, values, signatures = [], [], set()
    for c in flat:
        n, m, h = c["prompt_tokens"], c["completion_tokens"], c["inputs_sha256"]
        check(re.fullmatch("[0-9a-f]{64}", h) and h not in signatures, "invalid or repeated physical call")
        signatures.add(h)
        check(type(n) is type(m) is int and 0 < n and 0 < m == len(c["tokens"]) and n + m <= 40960
              and all(finite(v) and v <= 1e-6 for v in c["tokens"]), "invalid teacher tokens")
        values.append(math.fsum(c["tokens"]))
        check(finite(values[-1]) and values[-1] <= 1e-6, "invalid alias log score")
        lengths.append(n + m)
        g.update(alias_sequences=1, teacher_input=n, teacher_target=m)
    check((g["teacher_input"], g["teacher_target"]) == (t["prompt_tokens"], t["completion_tokens"]),
          "wrong physical teacher cost")

    # Teacher50 assigns indices by first use, independently of JSON key order.
    seen = set()
    for k in "DHPG":
        for group in index[k]:
            check(group and all(type(i) is int and 0 <= i < len(flat) for i in group)
                  and len(set(group)) == len(group), "invalid alias indices")
            for i in group:
                check(i in seen or i == len(seen), "noncanonical physical order")
                seen.add(i)
            g["all_plans_alias_sequences"] += len(group)
    check(len(seen) == len(flat), "unreferenced physical call")
    base = len(sizes) + sum(sizes)
    corrections = len(index["P"]) - base
    check(len(index["G"]) == len(sizes) and len(index["D"]) == len(index["H"]) == base
          and 0 <= corrections <= sum(sizes), "invalid plan sizes")
    offset = 0
    for factual, size in zip(index["G"], sizes, strict=True):
        for k in "DHP":
            check(index[k][offset] == factual and all(len(group) == len(factual)
                  for group in index[k][offset+1:offset+1+size]), "misaligned factual or edit")
        offset += 1 + size
    g["union_plan_corrections"] = corrections
    plan = index[mode]
    check(t["score_paths"] == [BACKEND] * len(plan), "wrong scorer path")
    for group, calls, logs in zip(plan, t["trainer_calls"], t["log_scores"], strict=True):
        for i, c, v in zip(group, calls, logs, strict=True):
            check(c == flat[i] and finite(v) and v == values[i], "invalid arm projection")
            g.update(logical_alias_sequences=1, logical_teacher_input=c["prompt_tokens"],
                     logical_teacher_target=c["completion_tokens"])
    g["scored_boards"] = len(plan)
    ordered = sorted(range(len(flat)), key=lengths.__getitem__, reverse=True)
    pos = 0
    for batch in batches:
        check(pos < len(ordered) and all(type(i) is int for i in batch), "extra or invalid batch")
        width = lengths[ordered[pos]]
        size = min(8, max(1, 3584 // width))
        check(batch == ordered[pos:pos+size], "wrong physical batch")
        g.update(microbatches=1, teacher_padded_positions=width * len(batch))
        pos += len(batch)
    check(pos == len(flat), "incomplete physical batches")
    g["teacher_padding"] = g["teacher_padded_positions"] - sum(lengths)


def charge_edits(y, mode, rows, g):
    edits = iter(y["edits"])
    g["edits"] = len(y["edits"])
    for row in rows:
        board = row["waves"][-1]["board"]
        for i, card in enumerate(board if mode != "G" else []):
            e = next(edits, None)
            check(e and (e["episode"], e["wave"], e["reader"]) ==
                  (row["episode"], card["wave"], card["reader"]), "missing or reordered edit")
            if mode != "P":
                check("trace" not in e and "correction" not in e, "unexpected repair trace")
                continue
            a = e["trace"]
            cone, r0, rd = a["cone"], a["r0"], a["rd"]
            lost = rd["removed"]
            check(r0["removed"] == [i] and lost and lost[0] == i and lost == sorted(set(lost))
                  and cone == sorted(set(cone)) and set(lost) <= set(cone) <= set(range(i, len(board))),
                  "invalid dependency trace")
            hard, changed = len(cone) > 1, len(lost) > 1
            check(changed == (e["correction"] is not None) == (r0["sha256"] != rd["sha256"]),
                  "unjustified correction")
            for k, trace in (("r0", r0), ("rd", rd)):
                check(trace["inserted"] == [[w, r] for w, r, status in trace["checked"]
                                            if status == "posted"], "repair inventory mismatch")
                g[k+"_candidates"] += len(trace["checked"])
                g[k+"_insertions"] += len(trace["inserted"])
                g[k+"_repaired"] += int(bool(trace["inserted"]))
            g.update(hard_cascades=int(hard), rd_cascades=int(changed),
                     substituted_roots=int(bool(r0["inserted"])), avoided_cascades=int(hard and not changed),
                     partial_rescues=int(changed and len(lost) < len(cone)),
                     lost_descendants=len(lost)-1, saved_descendants=len(cone)-len(lost))
    check(next(edits, None) is None and g["scored_boards"] == len(rows) + g["edits"] + g["rd_cascades"],
          "unexpected edit or board count")


def charge_policy(x, s, caps, g):
    rows = x["rows"]
    check(x["inference_stack"]["enforce_eager"] is False and x["inference_stack"]["scheduler_verified"]
          and x["serving_step"] == s["step"] - 1 and x["group_size"] == 4, "wrong rollout stack or step")
    check(len(rows) == len({r["episode"] for r in rows}) == 64 and len(set(s["questions"])) == 16
          and [r["problem"] for r in rows] == [q for q in s["questions"] for _ in range(4)],
          "wrong rollout inventory")
    for row in rows:
        waves = row["waves"]
        last = waves[-1]
        check(not waves[0]["board_before"] and last["answerer"], "missing final or nonempty start")
        g.update(posts=len(last["board"]), final_cut=int(last["answerer"]["finish"] == "length"),
                 unparsable=int(not row["parsable"]), empty=int(not last["board"]))
        calls = [(a["call"], 0) for w in waves for a in w["readers"]]
        readers = len(calls)
        for w in waves:
            samples = w.get("answerer_samples", [])
            if w["answerer"] is None:
                check(not samples, "extra answer")
            else:
                check(len(samples) == 1 and all(samples[0][k] == v for k, v in w["answerer"].items()),
                      "missing or inconsistent answer")
                calls.append((samples[0], 1))
        check(readers <= 64 and len(calls)-readers <= 3, "excess policy calls")
        g.update(reader_calls=readers, answerer_calls=len(calls)-readers)
        for call, role in calls:
            n, m, cached = (call[k] for k in TOKENS)
            check(type(n) is type(m) is type(cached) is int and 0 <= cached <= n == len(call["prompt_ids"])
                  and 0 < m == len(call["completion_ids"]) <= call["cap"] == caps[role]
                  and call["finish"] in ("stop", "length") and (call["finish"] != "length" or m == caps[role]),
                  "invalid policy call")
            g.update(policy_calls=1, policy_cuts=int(call["finish"] == "length"),
                     policy_input=n, policy_output=m, policy_cached_input=cached)
    totals = (g["policy_input"], g["policy_output"], g["policy_cached_input"])
    check(g["policy_calls"] == x["calls_checked"] and totals == tuple(x[k] for k in TOKENS)
          == tuple(s["rollout_cost"][k] for k in TOKENS), "incorrect policy cost")


def inspect_update(folder, config, pin=None):
    s, _ = read(folder/"summary.json", pin)
    arm, seed = config["arm"], config["seed_index"]
    caps = config["reader_cap"], config["answerer_cap"]
    check(caps in ((32, 16), (64, 32)) and s["config_digest"] == digest(config)
          and s["arm"] == arm and s["seed_index"] == seed and folder.parent.name == f"{arm}-s{seed}"
          and 1 <= s["step"] <= 8 and folder.name == f"update_{s['step']}"
          and s["rollouts"] == 64 and len(s["optimizer_steps"]) == 8, "run or configuration mismatch")
    x, _ = read(folder/"rollout.json", s["files"]["rollout.json"])
    y, _ = read(folder/"scores.json", s["files"]["scores.json"])
    rows, t = x["rows"], y["scoring"]
    check(y["arm"] == arm and y["trajectory_sha256"] == digest(rows)
          and set(y["factual"]) == {r["episode"] for r in rows}, "stale score table")
    g = Counter(steps=1, policy_trajectories=64, questions=16, optimizer_steps=8)
    charge_policy(x, s, caps, g)
    charge_union(t, MODE[arm], [len(r["waves"][-1]["board"]) for r in rows], g)
    charge_edits(y, MODE[arm], rows, g)
    for label, data, summary in (("rollout", x, s["rollout_cost"]), ("credit", t, s["credit"])):
        sec = data["gpu_seconds"]
        check(finite(sec) and sec >= 0 and sec == data["wall_seconds"] == summary["gpu_seconds"],
              "invalid " + label + " timing")
        g[label+"_seconds"] = sec
    check(finite(s["elapsed_this_attempt"]) and s["elapsed_this_attempt"] > 0, "invalid update timing")
    g["elapsed_this_attempt"] = s["elapsed_this_attempt"]
    g["zero_gradient_steps"] = sum(step["gradient_norm"] == 0 for step in s["optimizer_steps"])
    for field in TOKENS[:2]:
        n = s["old_policy_scoring"][field]
        m = sum(step[field] for step in s["optimizer_steps"])
        check(type(n) is int and n >= 0 and m == 2*n, "inconsistent optimizer replay cost")
        g["old_policy_"+field] = n
        g["optimizer_"+field] = m
    return g, t["union_sha256"]


def inspect(folder, config):
    return inspect_update(folder, config)[0]


def main():
    root = Path.cwd()
    check(root.name in ("wiki", "musique", "hotpot") and root.parent.name == "fit50", "use fit50 worker")
    wanted = set(sys.argv[1:])
    seen, first, output = set(), {}, {}
    for home in sorted((root/"results/clean_train").glob("*-s*")):
        if wanted and home.name not in wanted:
            continue
        folders = {p.parent for p in home.glob("update_*/summary.json*") if p.name in ("summary.json", "summary.json.gz")}
        if not folders:
            continue
        config, _ = read(home/"config.json")
        counts = Counter()
        for i in range(1, len(folders)+1):
            folder = home/f"update_{i}"
            check(folder in folders, "non-contiguous committed updates")
            g, h = inspect_update(folder, config)
            if i == 1:
                check(first.setdefault(config["seed_index"], h) == h, "initial union differs across arms")
            counts.update(g)
        seen.add(home.name)
        output[home.name] = counts
    check(seen and wanted <= seen, "missing requested commits")
    for name, counts in output.items():
        print(name, json.dumps(counts, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
