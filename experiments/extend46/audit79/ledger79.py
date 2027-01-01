"""Independent MuSiQue fit50 resource ledger. Run python -B audit79/ledger79.py 4 or 5.

Read anonymous training receipts, per-update shadows and cost records. No
trainer-side libraries, policy inference, question text, labels or checkpoint
data are accessed here. Timing63 records *wave delays*, not elapsed time.
"""
from collections import Counter
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = "50ef02a96d9f8d209320a8523a509ce3b5dc0384f68f15c691f6f306f2f2b403"
S5_RECEIPT = "453ba83d6db220cfd8aed3a1ca47f28ec2c2262d2c40b4a546ec8b3fc7aea60b"
S5_RELEASE = "ffe9c4903aa5cb4ef8d03b4b5873062fd73241e56a08159b39ae9713529b0ccf"
RUNTIME = "8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9"
DEV = "8454efbb2719ec79225c1eb45db0ff5996c1b109a7b30a6012423d8222fae228"
INPUTS = "f534206d811b7e783aac29f430d583c686f978194019197cf5aeb8c022e192e6"
ARMS = ("F-CS", "S", "R0", "RD")
TIMES = ("rollout_seconds", "credit_seconds", "elapsed_this_attempt")
FIELDS = """questions policy_trajectories steps optimizer_steps zero_gradient_steps
    no_action_steps train_em posts empty unparsable policy_cuts final_cut zero_factual
    reader_calls answerer_calls policy_calls policy_input policy_cached_input policy_output
    alias_sequences all_plans_alias_sequences microbatches teacher_input teacher_target
    teacher_padding teacher_padded_positions old_policy_prompt_tokens old_policy_completion_tokens
    optimizer_prompt_tokens optimizer_completion_tokens edits union_plan_corrections
    scored_boards logical_alias_sequences logical_teacher_input logical_teacher_target""".split()
SOURCES = dict(shadow="audit50/shadow.py", rescue="audit61/rescue.py",
               cost="audit62/run_cost.py", timing="audit63/timing63.py",
               decomp="audit51/decompose.py", signal="audit62/credit_signal.py")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def archive():
    raw = (ROOT/"audit78/evidence.sha256").read_bytes()
    need(digest(raw) == PREVIOUS, "audit78 anchor")
    manifest = {path: h for h, path in (line.split("  ", 1) for line in raw.decode().splitlines())}
    for p in (*SOURCES.values(), "audit61/groups8.py", "audit50/cost.py"):
        need(digest((ROOT/p).read_bytes()) == manifest[p], "changed source " + p)
    return manifest


def names(head):
    suffix = "2-s1" if head in ("R0-s1", "RD-s1") else head
    return dict(receipt=f"evidence/fit50/verified/musique/{head}.json",
                timing=f"evidence/audit63/timing-musique-{head}.json",
                rescue=f"evidence/audit61/rescue-musique-{head}.json",
                cost=f"evidence/audit62/cost-musique-{suffix}.json",
                decomp=f"evidence/audit51/decomp-musique-{head}.json",
                signal=f"evidence/audit62/signal-musique-{head}.json",
                **{str(j): f"evidence/audit50/shadow-musique-{head}-{j}.json" for j in range(1, 9)})


def release(pins):
    return digest("".join(f"{pins[k]}  {k}\n" for k in sorted(pins)).encode())


def read_run(head, manifest):
    raw = {k: (ROOT/v).read_bytes() for k, v in names(head).items()}
    pins = {k: digest(v) for k, v in raw.items()}
    if head == "S-s5":
        need(pins["receipt"] == S5_RECEIPT and release(pins) == S5_RELEASE, "fifth S release")
    else:
        need(all(pins[k] == manifest[p] for k,p in names(head).items()), "archived run")
    return {k: json.loads(v) for k,v in raw.items()}, pins


def nonnegative(sequence):
    return all(type(x) is int and x >= 0 for x in sequence)


def trace(head, data, pins, first, pair):
    """Verify the eight update links independently of the cost aggregates."""
    r, c = data["receipt"], data["cost"]
    sig, dec, rescue, tm = [data[k] for k in ("signal", "decomp", "rescue", "timing")]
    need((r["run"],r["dataset"],r["backend"],r["caps"],r["review"]) ==
         (head,"musique","trainer_union50",[64,32],[]), "receipt settings")
    need(r["dev"] == DEV and r["initial"] == first["initial"] and
         all(x["runtime"] == RUNTIME for x in (r,c,sig,rescue)), "runtime, dev or initialization")
    for k, p in SOURCES.items():
        need(data["1" if k == "shadow" else k]["script"] == digest((ROOT/p).read_bytes()), "source "+k)
    arm = head.rsplit("-s", 1)[0]
    checkpoint = r["checkpoint"]
    need(set(checkpoint) == {"adapter_model.safetensors","adapter_config.json"} and
         all(r["files"][f"adapters/clean_train/{head}/update_8/{k}"] == v
             for k, v in checkpoint.items()), "final checkpoint")
    expected = {"R0-s1", "RD-s1"} if head in ("R0-s1","RD-s1") else {head}
    need(set(c["runs"]) == expected and set(tm["heads"]) == {head}, "wrong run set")
    row = c["runs"][head]
    need(sig["head"] == dec["head"] == rescue["head"] == head and
         sig["receipt"] == dec["receipt"] == rescue["proof"] == row["receipt"] == pins["receipt"] and
         sig["report"] == r["report"] and sig["decomp"] == pins["decomp"] and
         sig["rescue"] == tm["rescue"] == pins["rescue"] and rescue["inputs"] == INPUTS and
         rescue["partial"] is False and sig["training_only"] is True, "receipt binding")
    need(row["first_union"] == r["union_sha256"] == pair["union_sha256"] and
         data["1"]["source"] == first["summary"][arm] and
         data["1"]["physical"] == pair["cost"]["physical"]["sequences"], "first union")
    counts, total, seq = Counter(), Counter(), 0
    for j,(s,d,b) in enumerate(zip(sig["steps"],dec["steps"],rescue["steps"],strict=True),1):
        a = data[str(j)]
        summary = r["files"][f"results/clean_train/{head}/update_{j}/summary.json"]
        need(a["source"] == s["summary"] == b["summary"] == summary and
             a["head"] == head and a["script"] == data["1"]["script"] and
             a["training_only"] is True and a["runtime"] == RUNTIME and a["dataset"] == "musique" and
             s["step"] == d["step"] == a["step"] == j and
             s["shadow"] == d["shadow"] == b["shadow"] == pins[str(j)] and
             a["union_sha256"] == s["union_sha256"], "batch provenance")
        need(nonnegative([a["physical"],*a["counts"].values(),*b["counts"].values()]), "shadow counts")
        counts.update(a["counts"])
        total.update(b["counts"])
        seq += a["physical"]
    need(len(sig["steps"]) == 8 and total == Counter(rescue["totals"]), "batch coverage")
    t, wave = row["totals"], Counter(tm["heads"][head])
    need(seq == t["alias_sequences"] and counts["roots"] == total["roots"] == wave["roots"] == t["posts"]
         and counts["hard_cascades"] == total["hard_cascades"] == wave["cascades"]
         and counts["repaired_cascades"] == t["union_plan_corrections"]
         and wave["descendants"] == total["hard_lost"]
         and wave["direct"] + wave["indirect"] == wave["rescued"] == total["saved_original_descendants"]
         and sum(n for k,n in wave.items() if k.startswith("delay_")) == wave["too_late"], "wave alignment")
    return row, checkpoint["adapter_model.safetensors"]


def optimizer(t, events):
    need(len(events) == t["zero_gradient_steps"] <= 64, "zero gradient count")
    seen, empty = set(), 0
    for x in events:
        need(nonnegative(x.values()), "invalid zero step")
        index = (x["update"],x["epoch"],x["batch"])
        need(index not in seen and 1 <= index[0] <= 8 and 1 <= index[1] <= 2 and 1 <= index[2] <= 4,
             "invalid optimizer position")
        seen.add(index)
        need(x["samples"] == 16 and x["binary_rollouts"] == 0 and
             max(x["em_count"], x["zero_factual"]) <= 16 and
             max(x["posts"],x["cut"]) <= x["proposed"] <= 64*16, "zero batch totals")
        empty += int(x["actions"] == 0)
    need(empty == t["no_action_steps"], "no-action exposure count")
    for name, metric in (("em_count","train_em"), ("cut","policy_cuts"), ("posts","posts"),
                         ("proposed","reader_calls"), ("zero_factual","zero_factual")):
        need(sum(x[name] for x in events) <= 2*t[metric], "zero steps exceed total optimizer exposures")
    for field in ("prompt_tokens", "completion_tokens"):
        need(t["optimizer_"+field] == 2*t["old_policy_"+field], "optimizer replay multiplicity")


def charge(arm, row, r):
    t = row["totals"]
    need(nonnegative(t[k] for k in FIELDS), "negative or noninteger count")
    need(all(type(t[k]) in (int,float) and isfinite(t[k]) and t[k] >= 0 for k in TIMES) and
         t["rollout_seconds"] + t["credit_seconds"] <= t["elapsed_this_attempt"] == r["elapsed"],
         "duration reconciliation")
    n = t["policy_trajectories"]
    need(t["steps"] == 8 and t["questions"] == 128 and n == 512 == r["rollouts"] and
         t["optimizer_steps"] == 64 == r["optimizer_steps"], "scheduled exposure")
    need(max(t[k] for k in ("train_em","unparsable","final_cut","empty","zero_factual")) <= n and
         t["posts"] >= n - t["empty"] and t["final_cut"] <= t["policy_cuts"], "episode counts")
    readers, answers, calls = t["reader_calls"], t["answerer_calls"], t["policy_calls"]
    cap = 64*readers + 32*answers
    need(t["posts"] <= readers <= 64*n and n <= answers <= 3*n and calls == readers+answers and
         t["policy_input"] >= calls and t["policy_cached_input"] <= t["policy_input"]
         and calls <= t["policy_output"] <= cap and
         t["policy_cuts"] <= calls and calls + 31*t["policy_cuts"] <= t["policy_output"], "rollout cost")
    teacher = t["teacher_input"] + t["teacher_target"]
    need(teacher+t["teacher_padding"] == t["teacher_padded_positions"] and
         t["microbatches"] <= t["alias_sequences"] <= 8*t["microbatches"] and
         max(t["logical_alias_sequences"], t["alias_sequences"]) <= t["all_plans_alias_sequences"]
         and t["alias_sequences"] <= min(t["teacher_input"],t["teacher_target"]), "teacher cost")
    corrections = t["union_plan_corrections"] if arm in ("RD","R0") else 0
    need(t["posts"] == t["edits"] and t["scored_boards"] == n+t["edits"]+corrections,
         "logical projection")
    optimizer(t,row["zero_steps"])
    return dict({k:t[k] for k in (*FIELDS,*TIMES)}, policy_output_cap_for_calls=cap,
                policy_tokens=t["policy_input"]+t["policy_output"],
                policy_uncached_tokens=t["policy_input"]+t["policy_output"]-t["policy_cached_input"],
                teacher_tokens_before_padding=teacher,
                optimizer_tokens=t["optimizer_prompt_tokens"]+t["optimizer_completion_tokens"],
                old_policy_tokens=t["old_policy_prompt_tokens"]+t["old_policy_completion_tokens"],
                nonzero_gradient_steps=t["optimizer_steps"]-t["zero_gradient_steps"])


def contrasts(arms):
    need(set(arms) == set(ARMS) and all(set(v) == set(arms["S"]) for v in arms.values()), "arm coverage")
    def subtract(right, left):
        return {k: right[k] - left[k] for k in right}
    x, y = subtract(arms["S"], arms["F-CS"]), subtract(arms["RD"], arms["R0"])
    return {"X": x, "Y": y, "I": subtract(y,x)}


def table(arms):
    pct = {}
    for k,r in arms.items():
        pct[k] = {metric:100*r[metric]/r[den] for metric,den in
                  (("train_em","policy_trajectories"),("unparsable","policy_trajectories"),
                   ("empty","policy_trajectories"),("final_cut","policy_trajectories"),
                   ("policy_cuts","policy_calls"),("zero_gradient_steps","optimizer_steps"))}
    return dict(arms=arms, delta=contrasts(arms), rates_pct=pct, delta_pp=contrasts(pct))


def combine(rows):
    def total(values, field):
        return (fsum if field in TIMES else sum)(v[field] for v in values)
    fields = rows[0]["arms"]["S"]
    result = table({a: {k:total((row["arms"][a] for row in rows),k) for k in fields} for a in ARMS})
    for d, line in result["delta"].items():
        for k,v in line.items():
            check = total((row["delta"][d] for row in rows),k)
            need((isclose(check,v,abs_tol=1e-9,rel_tol=0) if k in TIMES else check == v),
                 "paired sum discrepancy")
        check = fsum(row["delta_pp"][d]["train_em"] for row in rows)/len(rows)
        need(isclose(check,result["delta_pp"][d]["train_em"],abs_tol=1e-12,rel_tol=0),
             "paired training rate")
    result["all_arms"] = {k:total(result["arms"].values(),k) for k in fields}
    return result


def auxiliaries(n, manifest):
    # Separate training reconstructions group by optimizer cell and by visible alias.
    # Both summaries are derived from the same trajectories as the cost records.
    docs = []
    for name, latest in (("effective","9c72da12752c15527054bb353e7d56edc5daf539620a030afc0c2e796c65424b"),
                         ("mask","ead08ac7a2132fdf4b3f47028f7d46f7e5848c1af925d7b125dd2731c19d0d67")):
        rel = f"evidence/audit65/{name}-musique-s{n}.json"
        raw = (ROOT/rel).read_bytes()
        need(digest(raw) == (manifest[rel] if n < 5 else latest), "secondary training anchor")
        doc = json.loads(raw)
        code = f"audit65/{name}65.py"
        need(doc["seed"] == n and doc["runtime"] == RUNTIME and set(doc["runs"]) == set(ARMS)
             and doc["script"] == digest((ROOT/code).read_bytes()) == manifest[code]
             and doc["helper"] == manifest["audit61/groups8.py"], "secondary source")
        docs.append(doc)
    return docs


def crosscheck(arm, receipt, row, effective, mask):
    e, m = effective["runs"][arm], mask["runs"][arm]
    need(e["receipt"] == m["receipt"] == receipt, "secondary receipt")
    t, counts = row["totals"], e["counts"]
    for k,v in (("calls","policy_calls"), ("reader","reader_calls"), ("posts","posts"),
                ("rollouts","policy_trajectories"), ("em","train_em"), ("zero_factual","zero_factual"),
                ("empty_steps","no_action_steps"), ("zero_steps","zero_gradient_steps")):
        need(t[v] == counts[k], "disagreement with cell counts")
    empty = [(x["update"],x["batch"],epoch) for x in e["empty"] for epoch in (1,2)]
    listed = [(x["update"],x["batch"],x["epoch"]) for x in row["zero_steps"] if x["actions"] == 0]
    need(sorted(empty) == sorted(listed), "no-action batch mismatch")
    cells = {(x["update"],x["batch"]):x["by_arm"][arm] for x in effective["matched_batches"]}
    for event in row["zero_steps"]:
        if event["actions"]:
            continue
        cell = cells[event["update"],event["batch"]]
        need(cell["active"] == 0 and cell["reader"] == event["proposed"] and
             cell["posts"] == event["posts"] and cell["zero_factual"] == event["zero_factual"]
             and cell["em"] == event["em_count"], "no-action event mismatch")
    groups = m["groups"]
    need(set(groups) == {"alias_present","no_alias"}, "alias partitions")
    group = Counter()
    for part in groups.values():
        need(nonnegative(part.values()) and part["active_correct"] <= part["correct"] <= part["rollouts"],
             "alias counts")
        group.update(part)
    yes, no = groups["alias_present"], groups["no_alias"]
    need(yes["rollouts"] == counts["covered"] and yes["correct"] == counts["em_with_alias"]
         and group["posts"] == t["posts"] and group["rollouts"] == t["policy_trajectories"]
         and group["correct"] == t["train_em"] and group["zero_score"] == t["zero_factual"]
         and group["active_episodes"] == counts["active_episodes"]
         and group["nonzero_readers"] == counts["active_reader"]
         and group["nonzero_readers"]+group["nonzero_answerers"] == counts["active"], "alias accounting")
    return dict(no_action_batches=len(e["empty"]), active_actions=counts["active"],
                active_reader_actions=counts["active_reader"], active_episodes=counts["active_episodes"],
                active_correct=group["active_correct"], with_alias=yes["rollouts"],
                without_alias=no["rollouts"], train_em_with_alias=yes["correct"],
                train_em_without_alias=no["correct"], active_without_alias=no["active_episodes"])


def paired(n, manifest, initial):
    rel = f"evidence/audit50/paired-musique-s{n}.json"
    raw = (ROOT/rel).read_bytes()
    need(digest(raw) == manifest[rel] == initial["paired"], "first release")
    pair = json.loads(raw)
    need((pair["dataset"],pair["seed_index"],pair["step"],pair["rollouts"],pair["stage"]) ==
         ("musique",n,1,64,"completed") and pair["violations"] == [] and
         all(pair[k] is True for k in ("same_initial_weights","same_sampled_calls_and_final_boards",
                                       "same_union","passed")), "unpaired first step")
    return pair


def run(k):
    need(type(k) is int and k in (4,5), "use a complete four- or five-seed prefix")
    manifest = archive()
    rel = "evidence/audit78/initial78.json"
    raw = (ROOT/rel).read_bytes()
    need(digest(raw) == manifest[rel], "prior first-step summary")
    starts = json.loads(raw)["seeds"]
    need(len(starts) == 5 and len({v["initial"] for v in starts}) == 1, "shared initialization")
    checked, by_seed, prefixes, weights = {}, {}, {}, set()
    for n in range(1,k+1):
        first = starts[n-1]
        pair = paired(n, manifest, first)
        secondary = auxiliaries(n,manifest)
        arms = {}
        for arm in ARMS:
            head = f"{arm}-s{n}"
            data, pins = read_run(head, manifest)
            row, weights_pin = trace(head, data, pins, first, pair)
            need(weights_pin not in weights, "duplicated final adapter")
            weights.add(weights_pin)
            checked[head] = release(pins)
            arms[arm] = charge(arm, row, data["receipt"])
            arms[arm].update(crosscheck(arm,pins["receipt"],row,*secondary))
        by_seed[str(n)] = table(arms)
        if n >= 4:
            prefixes[str(n)] = combine(list(by_seed.values()))
    return dict(status="checked",dataset="musique",training_only=True,seed_count=k,
                checked_releases=checked,previous=PREVIOUS,by_seed=by_seed,prefixes=prefixes,
                notes=[
                  "X = S minus F-CS. Y = RD minus R0. I = Y minus X. See delta for signed counts and durations.",
                  "Each arm revisits the same 128 training questions per seed. The questions column counts presentations. Counts include every charged first batch.",
                  "train_em counts matches during sampling across successive updates, with four trajectories per question. No final-model or held-out scores.",
                  "Rates are percentages of trajectories except policy_cuts (calls) and zero_gradient_steps (scheduled steps). Pooled rates use the pooled denominator. delta_pp is in percentage points.",
                  "active denotes a nonzero assigned advantage before the two optimizer epochs. no_action_batches counts distinct cells, no_action_steps counts both epochs.",
                  "Alias partitions are determined by the realized board and may differ across arms. Their counts are descriptive. The auxiliary checks use the same trajectories.",
                  "An empty board, a no-action optimizer step, a truncated answer and a parsing failure are different, potentially overlapping events.",
                  "policy_tokens includes cached prompts. policy_uncached_tokens subtracts the reported cache hits. policy_output_cap_for_calls is a ceiling for observed calls, not measured output.",
                  "Teacher positions include right padding only in teacher_padded_positions. The common union is charged once per physical evaluation. Logical projections are separate and must not be added to it.",
                  "Old-policy and optimizer counts describe scoring and two optimization passes. Zero gradient does not establish whether parameters changed.",
                  "Times are reported wall seconds for committed attempts. Rollout and credit are components of elapsed_this_attempt, not extra charges. No device-active time, queue wait, exact FLOPs or isolated optimizer time is claimed.",
                  "This offline audit binds released summaries to hashed receipts and reconciles redundant counters. It cannot reconstruct individual answers or timings. Equal schedules need not have equal realized workloads."])


if __name__ == "__main__":
    if sys.argv[1:] not in (["4"],["5"]):
        raise SystemExit("Usage: python -B audit79/ledger79.py 4|5")
    try:
        print(json.dumps(run(int(sys.argv[1])), sort_keys=True, allow_nan=False))
    except FileNotFoundError as exc:
        print("Missing evidence:", Path(exc.filename).name, file=sys.stderr)
        raise SystemExit(2)
    except (IndexError, KeyError, ValueError, TypeError, OSError, ZeroDivisionError) as exc:
        print("Invalid evidence:", str(exc) if type(exc) is ValueError else type(exc).__name__, file=sys.stderr)
        raise SystemExit(1)
