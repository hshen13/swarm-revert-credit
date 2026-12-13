# -*- coding: utf-8 -*-
"""Read-only CPU measurements for the KV-cache and concurrency chapters.  No model call, aggregates only.

 A15  token structure of reader prompts and what the prefix cache could and did reuse
      (training rollouts, Qwen3.5-9B, width 16, 32 tasks x 4 rollouts, untrained adapter)
 A16  the replay of one update as a prefix tree: total tokens against distinct tokens
 A17  time under concurrency: the wave lasts as long as its longest output; marginal time of each output
 A18  duplicates: written at the same time as the card they repeat, or after it was on the board
 A19  concurrency during training generation (8 rollouts submitted together)
"""
from collections import Counter, defaultdict
from statistics import mean, median

import numpy as np

from swarm.ours_v3 import CELLS, OUT as SMOKE, problems, read
from swarm.ours_v3_credit import OUT as CREDIT
from swarm.scoring import qa_normalize

BLOCK = 528


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def lcp_all(seqs):
    first = seqs[0]
    n = len(first)
    for s in seqs[1:]:
        n = min(n, lcp(first, s))
    return n


def trie_size(seqs):
    root = {}
    nodes = 0
    for s in seqs:
        node = root
        for t in s:
            nxt = node.get(t)
            if nxt is None:
                nxt = {}
                node[t] = nxt
                nodes += 1
            node = nxt
    return nodes


def med(x, d=0):
    return f"{median(x):.{d}f}" if x else "nan"


def a15(train):
    rows = train["rows"]
    block = train["inference_stack"]["cache_block_size"]
    shared, plen, unshared, clen = [], [], [], []
    later_frac, later_new, later_pot, later_real, later_len = [], [], [], [], []
    w1_real, ans_prompt, ans_cached = [], [], []
    for row in rows:
        prev = {}
        for wave in row["waves"]:
            calls = [(w["reader"], w["call"]) for w in wave["readers"] if w["used"]]
            if wave["answerer"]:
                ans_prompt.append(wave["answerer"]["prompt_tokens"])
                ans_cached.append(wave["answerer"]["cached_prompt_tokens"])
            if not calls:
                continue
            if wave["wave"] == 1:
                s = lcp_all([c["prompt_ids"] for _, c in calls])
                shared.append(s)
                for _, c in calls:
                    plen.append(len(c["prompt_ids"]))
                    unshared.append(len(c["prompt_ids"]) - s)
                    clen.append(len(c["completion_ids"]))
                    w1_real.append(c["cached_prompt_tokens"])
            else:
                for r, c in calls:
                    if r in prev:
                        k = lcp(prev[r], c["prompt_ids"])
                        later_frac.append(k / len(c["prompt_ids"]))
                        later_new.append(len(c["prompt_ids"]) - k)
                        later_pot.append(k // block * block)
                        later_real.append(c["cached_prompt_tokens"])
                        later_len.append(len(c["prompt_ids"]))
            for r, c in calls:
                prev[r] = c["prompt_ids"]
    p = np.asarray(plen)
    print(f"   cache block size {block} tokens; rollouts {len(rows)}")
    print(f"   wave 1: reader prompt tokens median {med(plen)}, p10 {np.percentile(p, 10):.0f}, p90 {np.percentile(p, 90):.0f};"
          f" shorter than one block {np.mean(p < block):.2f}, shorter than two blocks {np.mean(p < 2 * block):.2f}")
    print(f"           prefix common to the 16 readers of one rollout: median {med(shared)} tokens ({median(shared) / median(plen):.2f} of the prompt);"
          f" own part median {med(unshared)}; completion median {med(clen)}")
    print(f"           sum over 16 readers per rollout: prompt {sum(plen) / len(rows):.0f}, of which common prefix counted 16 times {16 * mean(shared):.0f}")
    print(f"           cached prompt tokens reported in wave 1: {sum(w1_real)} of {sum(plen)} ({sum(w1_real) / sum(plen):.3f})")
    print(f"   later waves ({len(later_frac)} calls): share of the prompt identical to the same reader's previous prompt, median {med(later_frac, 3)};"
          f" new tokens median {med(later_new)}; prompt median {med(later_len)}")
    print(f"           reusable in whole blocks {sum(later_pot)} tokens ({sum(later_pot) / sum(later_len):.3f} of later-wave prompt tokens);"
          f" reported cached {sum(later_real)} ({sum(later_real) / sum(later_len):.3f});"
          f" reusable without the block limit {sum(f * n for f, n in zip(later_frac, later_len)) / sum(later_len):.3f}")
    print(f"   answerer calls {len(ans_prompt)}: prompt median {med(ans_prompt)}, cached share {sum(ans_cached) / max(1, sum(ans_prompt)):.3f}")
    # replicate identity
    by = defaultdict(list)
    for row in rows:
        for w in row["waves"][0]["readers"]:
            by[row["problem"], w["reader"]].append(tuple(w["call"]["prompt_ids"]))
    same = sum(len(set(v)) == 1 for v in by.values())
    print(f"   wave-1 prompt of one reader identical across the rollouts of one task: {same}/{len(by)}")


def a16(train, replay_seconds, prefill_per_token):
    rows = train["rows"]
    seqs_by_rollout, seqs_by_task, allseq, prompts = [], defaultdict(list), [], []
    n_p = n_c = 0
    for row in rows:
        mine = []
        for wave in row["waves"]:
            for w in wave["readers"]:
                if not w["used"]:
                    continue
                c = w["call"]
                n_p += len(c["prompt_ids"])
                n_c += len(c["completion_ids"])
                s = tuple(c["prompt_ids"]) + tuple(c["completion_ids"])
                mine.append(s)
                prompts.append(tuple(c["prompt_ids"]))
        seqs_by_rollout.append(mine)
        seqs_by_task[row["problem"]].extend(mine)
        allseq.extend(mine)
    total = n_p + n_c
    per_rollout = sum(trie_size(s) for s in seqs_by_rollout)
    per_task = sum(trie_size(s) for s in seqs_by_task.values())
    whole = trie_size(allseq)
    by_task_prompts = defaultdict(list)
    i = 0
    for row in rows:
        for wave in row["waves"]:
            for w in wave["readers"]:
                if w["used"]:
                    by_task_prompts[row["problem"]].append(prompts[i])
                    i += 1
    prompt_trie_task = sum(trie_size(v) for v in by_task_prompts.values())
    distinct = len(set(prompts))
    per_prompt = Counter(prompts)
    print(f"   replayed outputs {len(allseq)}; prompt tokens {n_p}, completion tokens {n_c}, prompt share {n_p / total:.3f}")
    print(f"   distinct prompts {distinct}; outputs per distinct prompt mean {len(prompts) / distinct:.2f}, distribution {dict(sorted(Counter(per_prompt.values()).items()))}")
    print(f"   distinct tokens (prefix-tree nodes): within each rollout {per_rollout} ({total / per_rollout:.2f}x fewer);"
          f" within each task's rollouts {per_task} ({total / per_task:.2f}x); whole batch {whole} ({total / whole:.2f}x)")
    print(f"   prompt part of the per-task tree {prompt_trie_task} tokens; completion part {per_task - prompt_trie_task}")
    rate = replay_seconds / total
    print(f"   measured replay {replay_seconds:.1f} s for {total} tokens = {1000 * rate:.3f} ms per token (forward and backward, padded batches)")
    print(f"   arithmetic, not a measurement: per-task tree at the same rate {rate * per_task:.0f} s;"
          f" prompts forward only at the engine's prefill rate plus completions at the replay rate {prefill_per_token * prompt_trie_task + rate * (per_task - prompt_trie_task):.0f} s")


def lengths(row):
    for wave in row["waves"]:
        ls = [w["call"]["completion_tokens"] for w in wave["readers"]]
        if len(ls) >= 2:
            yield wave, ls


def a17(name, rows):
    zero = total = 0
    par, wmax, share_longest = [], [], []
    xs, ys = [], []
    unused_tokens = all_tokens = 0
    for row in rows:
        for wave, ls in lengths(row):
            used = all(w["used"] for w in wave["readers"])
            all_tokens += sum(ls)
            if not used:
                unused_tokens += sum(ls)
                continue
            order = sorted(ls, reverse=True)
            for l in ls:
                other = order[1] if l == order[0] else order[0]
                m = max(0, l - other)
                zero += m == 0
                total += 1
                xs.append(l)
                ys.append(m)
            par.append(sum(ls) / max(1, order[0]))
            wmax.append(order[0])
            share_longest.append((order[0] - order[1]) / max(1, order[0]))
    r = np.corrcoef(xs, ys)[0, 1] if len(set(ys)) > 1 else float("nan")
    print(f"   {name:<24} waves {len(wmax):>4}: longest output mean {mean(wmax):5.1f} tokens; outputs with zero marginal time {zero / total:.3f};"
          f" tokens written per decode step {mean(par):5.2f}; marginal of the longest / its length {mean(share_longest):.2f};"
          f" corr(length, marginal) {r:.2f}; tokens in waves that were discarded {unused_tokens / max(1, all_tokens):.3f}")


def a18(name, rows):
    kinds = Counter()
    for row in rows:
        board = []
        for wave in row["waves"]:
            new = []
            for w in wave["readers"]:
                if not w["used"] or w["card"] is None or w["check"] not in ("posted", "duplicate"):
                    continue
                key = (qa_normalize(w["card"]["answer"]), qa_normalize(w["card"]["quote"]))
                if w["check"] == "posted":
                    new.append((key, w["reader"]))
                    continue
                earlier = [r for k, r in board if k == key]
                same_wave = [r for k, r in new if k == key]
                if earlier:
                    kinds["own card from an earlier wave" if w["reader"] in earlier else "another reader's card from an earlier wave"] += 1
                elif same_wave:
                    kinds["written in the same wave"] += 1
                else:
                    kinds["other"] += 1
            board.extend(new)
    print(f"   {name:<24} duplicates {sum(kinds.values())}: {dict(kinds)}")


def a19(train):
    rows = train["rows"]
    steps, first, conc = [], [], []
    starts = defaultdict(list)
    for row in rows:
        w1 = row["waves"][0]
        starts[round(w1["start"], 1)].append(row)
        for w in w1["readers"]:
            c = w["call"]
            if c["completion_tokens"] >= 4:
                steps.append((c["last_token_time"] - c["first_token_time"]) / (c["completion_tokens"] - 1))
            first.append(c["first_token_time"] - c["sequence_start"])
    groups = Counter(len(v) for v in starts.values())
    secs = [row["seconds"] for row in rows]
    print(f"   rollouts submitted together (by wave-1 start time): {dict(sorted(groups.items()))}")
    print(f"   wave-1 decode step median {1000 * median(steps):.1f} ms; first token after median {median(first):.3f} s;"
          f" rollout seconds median {median(secs):.3f}, mean {mean(secs):.3f}")
    print(f"   generation: {train['gpu_seconds']:.1f} s for {len(rows)} rollouts = {train['gpu_seconds'] / len(rows):.2f} s per rollout;"
          f" prompt tokens {train['prompt_tokens']}, cached {train['cached_prompt_tokens']} ({train['cached_prompt_tokens'] / train['prompt_tokens']:.3f})")


def main():
    train = read(CREDIT / "qwen35_9b" / "C1" / "update_1" / "rollout.json")
    print("A15  prompt structure and prefix cache (training rollouts)")
    a15(train)
    print("A16  one update as a prefix tree")
    a16(train, 967.1678267978132, 0.0001402)
    print("A17  time under concurrency")
    items = problems()
    dev = {}
    for base, widths in CELLS.items():
        for width in widths:
            dev[base, width] = [read(SMOKE / base / f"b{width}" / f"{item.id.replace(':', '_')}.json") for item in items]
            a17(f"{base} B={width}", dev[base, width])
    a17("training qwen35_9b B=16", train["rows"])
    print("A18  duplicates")
    for (base, width), rows in dev.items():
        a18(f"{base} B={width}", rows)
    a18("training qwen35_9b B=16", train["rows"])
    print("A19  concurrency during training generation")
    a19(train)


if __name__ == "__main__":
    main()
