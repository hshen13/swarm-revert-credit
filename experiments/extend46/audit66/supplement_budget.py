"""Recount an already replayed answer57 inner block and one_wave supplement.

The caller authenticates the policy, plan and both seals independently and
replays the inputs before calling audit. This check does not reconstruct R1,
render prompts or run a model. Only new supplement calls enter the return value.
"""
from collections import Counter
from hashlib import blake2s
import json
from pathlib import Path
import re
import sys

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "audit63"))
import one_wave

b, check, digest = one_wave.b, one_wave.check, one_wave.digest
TOKENS = ("prompt_tokens", "cached_prompt_tokens", "uncached_prompt_tokens",
          "completion_tokens", "total_tokens", "uncached_tokens")
ACTION = "wave:5:answerer"


def _answer(text):
    """Apply the frozen single-line readout parser without opening any labels."""
    text = text.strip()
    if not re.fullmatch(r"ANSWER:[ \t]*\S[^\r\n]*", text, re.I):
        return None
    text = re.sub(r"<\|channel>thought.*?<channel\|>", "", text.rsplit("</think>", 1)[-1])
    match = re.fullmatch(r"[ \t]*(?:\*\*)?(?:final )?answer[ \t]*:(?:\*\*)?[ \t]*(.+)", text, re.I)
    return (match[1].strip().strip("*").strip() or None) if match else None


def _charge(group, number, meta, origin, probe):
    check(type(group) is list and len(group) == 1, "expected one answer per submission")
    c = group[0]
    payload = json.dumps([20261126, origin["episode"], ACTION], ensure_ascii=False,
                         separators=(",", ":")).encode()
    seed = int.from_bytes(blake2s(payload, digest_size=8).digest(), "big") >> 1
    cap = meta["caps"][1]
    check(c["problem"] == origin["problem"] and c["episode"] == origin["episode"] and
          c["action"] == ACTION and c["adapter"] is False and c["thinking"] is False and
          c["temperature"] == .7 and c["cap"] == cap and c["seed"] == seed and
          c["group"] == number and c["position"] == 0 and
          all(type(c[k]) is int for k in ("group", "position", "cap", "seed")), "wrong supplement call")
    request_id = digest([meta["mode"], number, 0, c["request"]])
    check(c["request_id"] == request_id and b._pin(c["input_hash"]) and b._pin(c["request"]),
          "unbound supplement call")
    p, h, n = c["prompt_tokens"], c["cached_prompt_tokens"], c["completion_tokens"]
    ids = c["completion_ids"]
    check(all(type(c[k]) is int for k in TOKENS) and 0 <= h <= p and 0 < p <= 40960-cap
          and type(ids) is list and 0 < n == len(ids) <= cap and c["completion_hash"] == digest(ids)
          and all(type(i) is int and i >= 0 for i in ids) and not set(ids[:-1]).intersection(meta["stops"]),
          "bad token accounting")
    cut = c["finish"] == "length"
    check((cut and n == cap) or (c["finish"] == "stop" and ids[-1] in meta["stops"]),
          "bad stop or truncation")
    ref = dict(request=c["request"], input=c["input_hash"], request_id=request_id,
               answer=_answer(c["text"]), cut=cut)
    check(digest(probe) == digest(ref), "probe does not match its billed call")
    cost = dict(zip(TOKENS, (p, h, p-h, n, p+n, p-h+n), strict=True))
    check(all(c[k] == v for k,v in cost.items()), "inconsistent token totals")
    return dict(cost, calls=1, adapted_calls=0, cut=int(cut))


def _check_board(row, ctrl, rule, parent):
    boards, w = row["boards"], row["wave"]
    signature = ctrl["board"]
    check(b._pin(signature), "invalid board digest")
    if rule == "H1":
        h1 = [card for card in boards["Card"] if card["wave"] > w+1 or card in boards["EWR"]]
        check(signature == digest(h1), "incorrect H1 board")
    # A one-wave board preserves every later original. Full replay verifies
    # the R1 candidate inventory. Here we independently test the change flag.
    differs = any(c["wave"] > w+1 and c not in boards[parent] for c in boards["factual"])
    check(ctrl["different"] is differs and differs == (signature != digest(boards[parent])),
          "incorrect one-wave difference")
    return differs


def audit(plan, rows, blob, extra, *, base_seal, extra_seal):
    """Check ordered reuse and count physical supplement requests, including zero-call blocks."""
    check(Path(one_wave.__file__).resolve() == D.parent/"audit63/one_wave.py", "wrong supplement module")
    check(digest(blob) == base_seal and digest(extra) == extra_seal and
          set(extra) == {"source","base","records","calls","counts","upper"} and
          extra["base"] == base_seal and extra["source"] == one_wave.source(), "unbound archives")
    meta, arc = blob["meta"], extra["calls"]
    check(meta["read_wave"] == 5 and b._pin(meta["policy_pin"]), "expected answer57 inner archive")
    cap = one_wave.upper(plan, meta["protocol"], meta["caps"])
    check(digest(extra["upper"]) == digest(cap), "changed supplement ceiling")
    b.budget.audit(plan, rows, blob, seal=base_seal)
    header = ("schema", "mode", "caps", "stops")
    check(set(arc) == {*header, "groups", "stats", "sha256"} and
          all(digest(arc[k]) == digest(meta[k]) for k in header) and
          digest({k:v for k,v in arc.items() if k != "sha256"}) == arc["sha256"],
          "incorrect supplement header or digest")
    groups = arc["groups"]
    check(type(groups) is list and type(extra["records"]) is list, "invalid supplement archive")
    origin = blob["calls"]["groups"][0][0]
    counts = Counter(assigned=len(plan), posted=0, unposted=0, uncalled=0, new=0, reused=0)
    empty = dict.fromkeys((*TOKENS, "calls", "adapted_calls", "cut"), 0)
    totals = Counter(empty)
    for j, (pos, row, base, entry) in enumerate(zip(plan, rows, blob["proof"]["rows"], extra["records"], strict=True)):
        status = row["status"]
        check(set(entry) == {"index","status","controls"} and type(entry["index"]) is int and
              entry["index"] == j and entry["status"] == status and
              status in ("posted","unposted","uncalled"), "wrong supplement position")
        counts[status] += 1
        controls = entry["controls"]
        check(type(controls) is dict and set(controls) == ({"H1","R1"} if status == "posted" else set()),
              "missing or extra one-wave control")
        if status != "posted":
            continue
        # Reset for each position. Earliest eligible matching request wins.
        # Never use repeat, sham or actual, even if their request hashes agree.
        known, boards = {}, {}
        for key in ("factual", *b.static.RULES):
            probe = base["probes"][key]
            sig = probe["request"]
            known.setdefault(sig, ("base",key,probe))
            check(boards.setdefault(digest(row["boards"][key]), sig) == sig and
                  digest(known[sig][2]) == digest(probe), "ambiguous static request")
        for rule, parent in (("H1","EWR"), ("R1","RD")):
            ctrl = controls[rule]
            check(set(ctrl) == {"board","different","tape","key","probe"}, "unexpected control fields")
            differs = _check_board(row, ctrl, rule, parent)
            counts[rule+"_different"] += int(differs)
            probe = ctrl["probe"]
            sig = probe["request"]
            check(boards.setdefault(ctrl["board"], sig) == sig, "same board with a different request")
            if sig in known:
                counts["reused"] += 1
            else:
                i = counts["new"]
                check(differs and pos["wave"]+2 < b.paired.END[meta["protocol"]] and i < len(groups),
                      "missing or ineligible supplement call")
                totals.update(_charge(groups[i], i, meta, origin, probe))
                known[sig] = ("supplement",rule,probe)
                counts["new"] += 1
            tape, key, first = known[sig]
            check((ctrl["tape"],ctrl["key"]) == (tape,key) and digest(first) == digest(probe),
                  "incorrect request reuse or pointer")
    check(digest(counts) == digest(extra["counts"]) and counts["new"]+counts["reused"] == 2*counts["posted"]
          and len(groups) == counts["new"] == totals["calls"] <= cap["calls"]
          and totals["completion_tokens"] <= cap["completion_tokens"], "wrong counts or unbilled calls")
    stats = dict(totals, roles=dict(reader=empty, answerer=dict(totals)), submissions=[1]*len(groups))
    check(digest(stats) == digest(arc["stats"]), "incorrect supplement aggregate")
    return dict(new=counts["new"], reused=counts["reused"], cut=totals["cut"], upper=cap,
                **{k:totals[k] for k in TOKENS})
