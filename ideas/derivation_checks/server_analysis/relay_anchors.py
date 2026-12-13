# -*- coding: utf-8 -*-
"""Read-only CPU measurements for DERIVATION_v9 (relay structure).  No model call, aggregates only.

Sections
 A1  J = a * s by width: a = last-hop fact on the final board, s = EM given that
 A2  owner behaviour by hop position: blind wave-1 rate, retries, guided against blind retries
 A3  readers without a gold paragraph: NONE / posted; rival cards per task
 A4  s against the number of rival cards
 A5  timing: decode step time by concurrency, prefill rate, wave time, one-agent rows
 A6  answer-anchored backward verification on the saved boards (uses only the gold final answer)
 A7  raw data: key matchability and collisions (train pool and the 50 development items in use)
 A8  dependence between hops inside a task
"""
import json
import re
from collections import Counter, defaultdict
from statistics import mean, median

import numpy as np

from swarm.ours_v3 import OUT as SMOKE, problems, read
from swarm.ours_v3_credit import cluster_correlation, gold_labels
from swarm.ours_v3_report import matches
from swarm.runtime import ROOT
from swarm.scoring import qa_normalize

CELLS = {"qwen35_9b": (2, 4, 8, 16), "gemma4_12b": (4, 16)}
ITEMS = problems()
LABELS = gold_labels("dev", {item.id for item in ITEMS})


def frac(hits, total):
    return f"{hits}/{total} ({hits / total:.2f})" if total else "0/0"


def med(values, digits=3):
    return f"{median(values):.{digits}f}" if values else "-"


def load(base, width):
    rows = []
    for item in ITEMS:
        row = read(SMOKE / base / f"b{width}" / f"{item.id.replace(':', '_')}.json")
        hops = LABELS[item.id]
        slots = item.policy_input().policy_evidence_indices(row.get("share_count", row["width"]))
        owners = {p: reader for reader, hand in enumerate(slots) for p in hand}
        owner_of = [owners[p] for _, p, _ in hops]
        outputs = []
        for wave in row["waves"]:
            for write in wave["readers"]:
                if not write["used"]:
                    continue
                posted = write["check"] == "posted"
                card = write["card"]
                text = (card["answer"] + "\n" + card["quote"]) if posted else ""
                raw = write["call"]["text"]
                mine = [h for h in range(len(hops)) if owner_of[h] == write["reader"]]
                outputs.append({
                    "wave": wave["wave"], "reader": write["reader"], "posted": posted, "check": write["check"],
                    "mine": mine,
                    "wrote": {h for h in mine if matches(hops[h][2], raw)},
                    "carried": {h for h in mine if posted and matches(hops[h][2], text)},
                    "card": card if posted else None, "call": write["call"],
                })
        rows.append({"item": item, "row": row, "hops": hops, "owner_of": owner_of, "outputs": outputs,
                     "em": int(row["em"])})
    return rows


def first_wave(outputs, hop, field):
    waves = [o["wave"] for o in outputs if hop in o[field]]
    return min(waves) if waves else None


def a1(base, width, rows):
    last_on = [first_wave(r["outputs"], len(r["hops"]) - 1, "carried") is not None for r in rows]
    all_on = [all(first_wave(r["outputs"], h, "carried") is not None for h in range(len(r["hops"]))) for r in rows]
    em = [r["em"] for r in rows]
    n = len(rows)
    with_last = [e for e, l in zip(em, last_on) if l]
    without = [e for e, l in zip(em, last_on) if not l]
    a = sum(last_on) / n
    s = sum(with_last) / len(with_last) if with_last else float("nan")
    print(f"   B={width:<2} EM {frac(sum(em), n)}   a {frac(sum(last_on), n)}   s {frac(sum(with_last), len(with_last))}"
          f"   EM without last hop {frac(sum(without), len(without))}   a*s {a * s:.3f}   all hops on board {sum(all_on)}")


def a2(base, width, rows):
    stats = defaultdict(lambda: defaultdict(list))
    hist = defaultdict(Counter)
    for r in rows:
        hops, outs = r["hops"], r["outputs"]
        for h, (position, _, _) in enumerate(hops):
            mine = [o for o in outs if h in o["mine"]]
            if not mine:
                continue
            w1 = [o for o in mine if o["wave"] == 1]
            stats[position]["wrote w1"].append(int(any(h in o["wrote"] for o in w1)))
            stats[position]["posted w1"].append(int(any(h in o["carried"] for o in w1)))
            stats[position]["wrote ever"].append(int(any(h in o["wrote"] for o in mine)))
            stats[position]["posted ever"].append(int(any(h in o["carried"] for o in mine)))
            fw = first_wave(outs, h, "carried")
            hist[position][fw if fw is not None else "never"] += 1
            # retries: outputs of the owner in waves >= 2 while the fact is not yet on the board
            prev = first_wave(outs, h - 1, "carried") if h > 0 else None
            for o in mine:
                if o["wave"] == 1 or (fw is not None and o["wave"] > fw):
                    continue
                if h == 0:
                    key = "retry (first hop, nothing to wait for)"
                else:
                    key = "retry, previous hop visible" if prev is not None and prev < o["wave"] \
                        else "retry, previous hop not visible"
                stats[position][key].append(int(h in o["carried"]))
                stats[position][key + " | wrote"].append(int(h in o["wrote"]))
    for position in ("first", "middle", "last"):
        s = stats[position]
        if not s:
            continue
        print(f"   B={width:<2} {position:<6} n={len(s['wrote w1']):>2}  wave 1: wrote {mean(s['wrote w1']):.2f} posted {mean(s['posted w1']):.2f}"
              f"   ever: wrote {mean(s['wrote ever']):.2f} posted {mean(s['posted ever']):.2f}   first posted in wave {dict(sorted(hist[position].items(), key=str))}")
        for key in ("retry (first hop, nothing to wait for)", "retry, previous hop not visible", "retry, previous hop visible"):
            if s[key]:
                print(f"        {key:<42} posted {frac(sum(s[key]), len(s[key]))}   wrote {frac(sum(s[key + ' | wrote']), len(s[key]))}")
    return stats


def a3(base, width, rows):
    non = Counter()
    own_wrong = Counter()
    rivals = []
    for r in rows:
        count = 0
        for o in r["outputs"]:
            if not o["mine"]:
                non["outputs"] += 1
                non["none"] += o["check"] == "none"
                non["posted"] += o["posted"]
                non[f"w{min(o['wave'], 2)} outputs"] += 1
                non[f"w{min(o['wave'], 2)} posted"] += o["posted"]
            else:
                own_wrong["outputs"] += 1
                own_wrong["posted without its fact"] += o["posted"] and not o["carried"]
            count += o["posted"] and not o["carried"]
        rivals.append(count)
    print(f"   B={width:<2} readers without gold paragraph: outputs {non['outputs']}, NONE {non['none'] / max(non['outputs'], 1):.2f}, "
          f"posted {non['posted'] / max(non['outputs'], 1):.3f} (wave 1 {non['w1 posted'] / max(non['w1 outputs'], 1):.3f}, later {non['w2 posted'] / max(non['w2 outputs'], 1):.3f})")
    print(f"        owners: outputs {own_wrong['outputs']}, posted a card without their gold fact {own_wrong['posted without its fact'] / max(own_wrong['outputs'], 1):.3f}")
    print(f"        cards on board that carry no gold fact, per task: mean {mean(rivals):.2f}, median {median(rivals)}, max {max(rivals)}, zero in {sum(x == 0 for x in rivals)} tasks")
    return rivals


def a4(base, cells):
    bins = defaultdict(list)
    for width, rows in cells.items():
        for r in rows:
            last = len(r["hops"]) - 1
            if first_wave(r["outputs"], last, "carried") is None:
                continue
            rivals = sum(o["posted"] and last not in o["carried"] for o in r["outputs"])
            key = "0-1" if rivals <= 1 else "2-3" if rivals <= 3 else "4-7" if rivals <= 7 else "8+"
            bins[key].append(r["em"])
    print("   other posted cards when the last-hop card is on board -> EM:  " +
          "   ".join(f"{k}: {frac(sum(v), len(v))}" for k, v in sorted(bins.items())))


def a5(base, width, rows):
    step, ttft, prompt, cached, completion, wave_time, later_wave_time, waves_run = [], [], [], [], [], [], [], []
    answer_wall, answer_prompt, total, prefill_rate = [], [], [], []
    for r in rows:
        row = r["row"]
        total.append(row["seconds"])
        n_waves = 0
        for wave in row["waves"]:
            calls = [w["call"] for w in wave["readers"] if w["used"]]
            if calls:
                n_waves += 1
                (wave_time if wave["wave"] == 1 else later_wave_time).append(wave["engine_end"] - wave["start"])
                if wave["wave"] == 1:
                    for c in calls:
                        if c["completion_tokens"] >= 4:
                            step.append((c["last_token_time"] - c["first_token_time"]) / (c["completion_tokens"] - 1))
                        ttft.append(c["first_token_time"] - c["sequence_start"])
                        prompt.append(c["prompt_tokens"])
                        completion.append(c["completion_tokens"])
                    first = min(c["first_token_time"] for c in calls) - min(c["sequence_start"] for c in calls)
                    prefill_rate.append(sum(c["prompt_tokens"] - c["cached_prompt_tokens"] for c in calls) / first)
                else:
                    cached.extend(c["cached_prompt_tokens"] / max(c["prompt_tokens"], 1) for c in calls)
            if wave["answerer"]:
                answer_wall.append(wave["answerer"]["wall_seconds"])
                answer_prompt.append(wave["answerer"]["prompt_tokens"])
        waves_run.append(n_waves)
    print(f"   B={width:<2} task seconds median {med(total)}   reader waves per task {dict(sorted(Counter(waves_run).items()))}")
    print(f"        wave 1: seconds {med(wave_time)}, later waves {med(later_wave_time)};  decode step {1000 * median(step):.1f} ms"
          f" (n={len(step)});  first token after {med(ttft)} s;  prefill {median(prefill_rate):.0f} tok/s")
    print(f"        reader prompt tokens median {med(prompt, 0)}, completion median {med(completion, 0)}, p90 {np.percentile(completion, 90):.0f}, "
          f"max {max(completion)};  cached share of later-wave prompts {med(cached, 2)}")
    print(f"        answerer call: wall {med(answer_wall)} s, prompt tokens {med(answer_prompt, 0)}, calls per task {len(answer_wall) / len(rows):.2f}")
    return median(step)


def one_agent(base):
    for name in ("no_thinking", "default", "long_thinking"):
        calls, em = [], []
        for item in ITEMS:
            path = SMOKE / base / name / f"{item.id.replace(':', '_')}.json"
            if path.is_file():
                d = read(path)
                calls.append(d["call"])
                em.append(int(d["em"]))
        if not calls:
            continue
        step = [(c["last_token_time"] - c["first_token_time"]) / (c["completion_tokens"] - 1)
                for c in calls if c["completion_tokens"] >= 4]
        print(f"   one agent {name:<13} n={len(calls)} EM {mean(em):.2f}  seconds median {med([c['wall_seconds'] for c in calls])}"
              f"  prompt tokens {med([c['prompt_tokens'] for c in calls], 0)}  completion tokens median {med([c['completion_tokens'] for c in calls], 0)}"
              f"  first token after {med([c['first_token_time'] - c['sequence_start'] for c in calls])} s"
              f"  decode step {1000 * median(step):.1f} ms")


def a6(base, width, rows):
    table = defaultdict(Counter)
    erasure = defaultdict(list)
    pairs = defaultdict(list)
    lam_num = lam_den = 0
    for r in rows:
        item, hops, outs = r["item"], r["hops"], r["outputs"]
        last = len(hops) - 1
        gold = {a for a in map(qa_normalize, item.answers) if a}
        cards = [o for o in outs if o["posted"]]
        depth = {}
        for i, o in enumerate(cards):
            if matches(gold, o["card"]["answer"]):
                depth[i] = 0
        changed = True
        while changed:
            changed = False
            for i, o in enumerate(cards):
                if i in depth:
                    continue
                span = qa_normalize(o["card"]["answer"])
                if len(span) < 2:
                    continue
                for j, d in list(depth.items()):
                    other = cards[j]
                    if other["reader"] != o["reader"] and f" {span} " in f" {qa_normalize(other['card']['quote'])} ":
                        depth[i] = d + 1
                        changed = True
                        break
        anchor = any(d == 0 for d in depth.values())
        last_on = any(last in o["carried"] for o in cards)
        index = {id(o): i for i, o in enumerate(cards)}
        v, post, oracle = [], [], []
        for o in outs:
            is_gold = bool(o["carried"])
            oracle.append(is_gold)
            post.append(float(o["posted"]))
            if not o["posted"]:
                v.append(0.0)
                continue
            i = index[id(o)]
            kind = "gold last hop" if last in o["carried"] else "gold earlier hop" if o["carried"] else "other card"
            status = ("V0 answer card" if depth.get(i) == 0 else "V+ chain-verified" if i in depth
                      else "unverified, anchor on board" if anchor else "unverified, no anchor")
            table[kind][status] += 1
            v.append(float(i in depth))
            if kind == "gold earlier hop":
                erasure["last hop on board" if last_on else "last hop not on board"].append(int(i in depth))
            if i not in depth:
                lam_den += 1
                lam_num += is_gold
        v, post = np.asarray(v), np.asarray(post)
        for name, x in (("posted (C1)", post), ("verified V", v),
                        ("V + 0.25 * posted-unverified", v + 0.25 * (post - v)),
                        ("V + 0.50 * posted-unverified", v + 0.50 * (post - v))):
            pairs[name].append((x - x.mean(), oracle))
    print(f"   B={width:<2} status of posted cards by what they carry")
    for kind in ("gold last hop", "gold earlier hop", "other card"):
        print(f"        {kind:<17} " + ", ".join(f"{k}: {n}" for k, n in sorted(table[kind].items())))
    for key in ("last hop on board", "last hop not on board"):
        print(f"        earlier-hop gold cards verified | {key:<22} {frac(sum(erasure[key]), len(erasure[key]))}")
    print(f"        share of gold among posted unverified cards (oracle, a measurement, not a credit input): {frac(lam_num, lam_den)}")
    for name, pair in pairs.items():
        c = cluster_correlation(pair)
        print(f"        task-centred r with the oracle, {name:<30} {c['r']:.3f}")


def a7():
    def scan(records, name):
        key_in_gold, collisions, seeds, answer_elsewhere, shapes = [], [], [], [], Counter()
        answer_in_gold_last = []
        for rec in records:
            paragraphs = {p["idx"]: p for p in rec["paragraphs"]}
            norm = {i: f" {qa_normalize(p['title'] + ' ' + p['paragraph_text'])} " for i, p in paragraphs.items()}
            title = {i: qa_normalize(p["title"]) for i, p in paragraphs.items()}
            dec = rec["question_decomposition"]
            shapes[rec["id"].split("__")[0]] += 1
            q = f" {qa_normalize(rec['question'])} "
            for h, hop in enumerate(dec):
                refs = [int(x) - 1 for x in re.findall(r"#(\d+)", hop["question"])]
                g = hop["paragraph_support_idx"]
                if g is None or g not in norm:
                    continue
                if not refs:
                    seeds.append(int(bool(title[g]) and f" {title[g]} " in q))
                for j in refs:
                    if j >= len(dec):
                        continue
                    key = qa_normalize(dec[j]["answer"])
                    if not key:
                        continue
                    key_in_gold.append(int(f" {key} " in norm[g]))
                    collisions.append(sum(f" {key} " in text for i, text in norm.items() if i != g))
            final = {a for a in map(qa_normalize, [rec["answer"], *rec.get("answer_aliases", [])]) if a}
            g_last = dec[-1]["paragraph_support_idx"]
            supporting = {hop["paragraph_support_idx"] for hop in dec}
            answer_elsewhere.append(sum(any(f" {a} " in text for a in final) for i, text in norm.items() if i not in supporting))
            if g_last in norm:
                answer_in_gold_last.append(int(any(f" {a} " in norm[g_last] for a in final)))
        print(f"   {name}: {len(records)} questions, shapes {dict(sorted(shapes.items()))}")
        print(f"        key of a dependent hop (answer of the hop it refers to) appears in that hop's gold paragraph: {frac(sum(key_in_gold), len(key_in_gold))}")
        print(f"        other paragraphs that contain the same key string: mean {mean(collisions):.2f}, none in {frac(sum(c == 0 for c in collisions), len(collisions))}")
        print(f"        first-type hops (no reference): title of the gold paragraph appears in the question: {frac(sum(seeds), len(seeds))}")
        print(f"        final answer string appears in the last hop's gold paragraph: {frac(sum(answer_in_gold_last), len(answer_in_gold_last))}")
        print(f"        non-supporting paragraphs that contain the final answer string: mean {mean(answer_elsewhere):.2f}, none in {frac(sum(c == 0 for c in answer_elsewhere), len(answer_elsewhere))}")

    ids = {item.id.split(":", 1)[1] for item in ITEMS}
    dev = []
    with (ROOT / "data/raw/musique_dev.jsonl").open() as stream:
        for line in stream:
            rec = json.loads(line)
            if rec["id"] in ids:
                dev.append(rec)
    scan(dev, "development items in use")
    train = []
    with (ROOT / "data/raw/musique_train.jsonl").open() as stream:
        for line in stream:
            rec = json.loads(line)
            if rec.get("answerable", True):
                train.append(rec)
            if len(train) == 5000:
                break
    scan(train, "train, first 5000 answerable")


def a8(base, width, rows):
    pairs_posted, pairs_wrote = [], []
    all_on, prod = [], []
    marg = defaultdict(list)
    for r in rows:
        on = [int(first_wave(r["outputs"], h, "carried") is not None) for h in range(len(r["hops"]))]
        wr = [int(first_wave(r["outputs"], h, "wrote") is not None) for h in range(len(r["hops"]))]
        pairs_posted.append((on[0], on[-1]))
        pairs_wrote.append((wr[0], wr[-1]))
        all_on.append(int(all(on)))
        marg[len(on)].append(on)
    def phi(pairs):
        x, y = np.asarray(pairs).T
        return float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else float("nan")
    expected = 0.0
    for length, rowsets in marg.items():
        m = np.asarray(rowsets).mean(0)
        expected += len(rowsets) * float(np.prod(m))
    print(f"   B={width:<2} first-hop and last-hop facts in the same task: phi(posted) {phi(pairs_posted):+.2f}, phi(wrote) {phi(pairs_wrote):+.2f};  "
          f"all hops on board {sum(all_on)} tasks, product of marginals predicts {expected:.1f}")


def main():
    for base, widths in CELLS.items():
        cells = {width: load(base, width) for width in widths}
        print(f"\n================ {base} ================")
        print("A1. J = a * s")
        for width, rows in cells.items():
            a1(base, width, rows)
        print("A2. owners by hop position")
        for width, rows in cells.items():
            a2(base, width, rows)
        print("A3. readers without a gold paragraph, rival cards")
        for width, rows in cells.items():
            a3(base, width, rows)
        print("A4. selection against rivals, widths pooled")
        a4(base, cells)
        print("A5. timing")
        steps = {width: a5(base, width, rows) for width, rows in cells.items()}
        one_agent(base)
        xs, ys = np.asarray(list(steps)), np.asarray(list(steps.values()))
        if len(xs) >= 2:
            t1, t0 = np.polyfit(xs, ys, 1)
            print(f"   affine fit of the decode step over widths: t(b) = {1000 * t0:.2f} ms + {1000 * t1:.3f} ms * b")
        print("A6. answer-anchored backward verification")
        for width, rows in cells.items():
            a6(base, width, rows)
        print("A8. dependence between hops")
        for width, rows in cells.items():
            a8(base, width, rows)
    print("\n================ raw data ================")
    print("A7. keys and collisions")
    a7()


main()
