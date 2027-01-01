"""Per paired.block request budgets and accounting. Pure Python. No timing estimates.

A call is one sampled sequence, not one engine submission. Reader groups
contain up to 16 requests, answerer groups one. Totals exclude work outside
the block (warmup, qualification, etc.). Run paired.block replay separately
to authenticate prompts, frontier membership, admission, native decoding,
text and model identity. This audit checks schedule and archive arithmetic.
"""
from collections import Counter
from hashlib import blake2s, sha256
import json
import re

END = {"natural": 5, "fixed": 4}
RULES = ("Card", "EWR", "Repair", "R0", "RD")
KEYS = ("question", "seed", "rollout", "wave", "reader", "draw")
META = {"schema","mode","protocol","caps","stops","plan","view","read_wave"}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                             allow_nan=False).encode()).hexdigest()


def upper(protocol, positions, caps=(32,16)):
    """One board. positions[w-1] counts assigned slots, not observed posts.

    Natural: an answer at wave 2 ends the run. Otherwise at most one
    answer in each wave 3,4,5. Fixed: answer only in wave 4. A resumed
    trajectory consumes only waves strictly AFTER its source. Allow each
    assigned position to post and all five static requests to be distinct.
    Bounds are conservative and need not be jointly attainable.
    """
    check(protocol in END and len(positions)==END[protocol]-1 and
          all(type(x) is int and 0<=x<=16 for x in positions),
          "invalid position counts")
    check(tuple(caps) in ((32,16),(64,32)) and all(type(x) is int for x in caps), "wrong caps")
    out = Counter()
    for w,n in enumerate((1,*positions)):
        waves = END[protocol]-1-w
        answers = min(3,waves+1) if protocol=="natural" else 1
        # Two trajectories (intact and repeat or sham and suppression),
        # each plus one fresh final read. Static probes only for posts.
        out["reader"] += n * 2 * 16 * waves
        out["answerer"] += n * (2 * (answers+1) + (5 if w else 0))
        out["groups"] += n * 2 * waves
    out["groups"] += out["answerer"]
    out["calls"] = out["reader"] + out["answerer"]
    out["completion_tokens"] = out["reader"]*caps[0] + out["answerer"]*caps[1]
    return dict(out)


def audit(plan, records, blob, *, seal):
    """Check a sealed block. Counts describe its source archive, even if synthetic.

    The caller must independently authenticate the seal and any policy_pin.
    Its presence selects common wave-5 probes without changing native timing.
    """
    check(digest(blob)==seal and digest(records)==blob["records_sha256"], "unbound archive")
    meta, arc, proof = blob["meta"], blob["calls"], blob["proof"]
    check(type(meta) is dict and set(meta) in (META, META | {"policy_pin"})
          and type(meta["schema"]) is int and meta["schema"]==1, "invalid block metadata")
    pinned = "policy_pin" in meta
    if pinned:
        check(type(meta["policy_pin"]) is str and re.fullmatch("[0-9a-f]{64}",meta["policy_pin"]),
              "invalid policy commitment")
    protocol, caps, mode = meta["protocol"], meta["caps"], meta["mode"]
    read_wave = meta["read_wave"]
    check(protocol in END and type(read_wave) is int and read_wave==(5 if pinned else END[protocol])
          and mode in ("base","reader")
          and digest(plan)==meta["plan"] and plan and len(plan)==len(records)==len(proof["rows"]),
          "missing positions or wrong schedule")
    check(digest({k:v for k,v in arc.items() if k!="sha256"})==arc["sha256"]
          and all(meta[k]==arc[k] for k in ("mode","caps","stops","schema")), "wrong call archive")
    groups, offsets = arc["groups"], proof["offsets"]
    end = END[protocol]
    positions, posts = [0]*(end-1), [0]*(end-1)
    total, branches, by_role = Counter(), {}, {"reader":Counter(), "answerer":Counter()}
    idx = start = reused = 0
    problem = groups[0][0]["problem"]
    ordinal = plan[0]["rollout"]
    episode = f"I8:A1:16:{problem}:{ordinal}"
    native_requests, probe_requests = set(), set()

    def charge(name, *, after=0, probe=None, native=None):
        nonlocal idx, start
        check(idx<len(offsets), "missing branch")
        off = offsets[idx]
        idx += 1
        stop = off["end"]
        check(off["branch"]==name and off["start"]==start and start<stop<=len(groups),
              "branch offset or order mismatch")
        counts, sequence, seen = Counter(groups=stop-start), [], set()
        for j in range(start,stop):
            batch = groups[j]
            check(batch and len(batch)<=16, "invalid group size")
            slots = []
            for pos,c in enumerate(batch):
                m = re.fullmatch(r"wave:([1-5]):(reader:([0-9]|1[0-5])|answerer)", c["action"])
                check(m and c["action"] not in seen, "invalid or duplicate action")
                seen.add(c["action"])
                w, role = int(m[1]), ("reader" if m[3] else "answerer")
                if not pos:
                    sequence.append((w,role))
                limit = read_wave if probe is not None else end
                check(sequence[-1]==(w,role) and after<w<=limit and c["episode"]==episode and
                      c["problem"]==problem and c["group"]==j and c["position"]==pos and
                      c["request_id"]==digest([mode,j,pos,c["request"]]), "invalid suffix request")
                if pinned:
                    payload = json.dumps([20261126,episode,c["action"]],separators=(",",":"),
                                         ensure_ascii=False).encode()
                    seed = int.from_bytes(blake2s(payload,digest_size=8).digest(),"big") >> 1
                    check(type(c["seed"]) is int and c["seed"]==seed, "action seed mismatch")
                if role=="reader":
                    slots.append(int(m[3]))
                elif pinned and protocol=="fixed":
                    (probe_requests if probe is not None else native_requests).add(c["request"])
                check(c["cap"]==caps[int(role=="answerer")] and
                      c["adapter"] is (role=="reader" and mode=="reader"), "cap or routing drift")
                p,h,n = (c[k] for k in ("prompt_tokens","cached_prompt_tokens","completion_tokens"))
                check(all(type(x) is int for x in (p,h,n)) and 0<=h<=p and p>0 and
                      0<n==len(c["completion_ids"])<=c["cap"] and
                      digest(c["completion_ids"])==c["completion_hash"] and
                      (c["finish"]=="stop" or (c["finish"]=="length" and n==c["cap"])),
                      "invalid token counts")
                bill = dict(prompt_tokens=p,cached_prompt_tokens=h,uncached_prompt_tokens=p-h,
                            completion_tokens=n,total_tokens=p+n,uncached_tokens=p-h+n)
                check(all(c[k]==v for k,v in bill.items()), "wrong call cost")
                bill.update(calls=1,cut=int(c["finish"]=="length"),adapted_calls=int(c["adapter"]))
                by_role[role].update(bill)
                counts.update(bill)
                counts[role] += 1
            check(slots==sorted(set(slots)) and (w!=1 or slots==list(range(16))),
                  "reader order or incomplete wave 1")
        if probe is not None:
            check(sequence==[(read_wave,"answerer")] and probe["request"]==c["request"]
                  and probe["request_id"]==c["request_id"] and probe["input"]==c["input_hash"],
                  "wrong forced readout")
        else:
            final = native["wave"]
            check(after<final<=end and 2<=final and native["cut"] is (c["finish"]=="length"),
                  "invalid stopping stage")
            expected = []
            if protocol=="natural":
                for i in range(after+1,final):
                    if i>=3:
                        expected.append((i,"answerer"))
                    expected.append((i,"reader"))
            else:
                check(final==end, "wrong fixed answer stage")
                expected = [(i,"reader") for i in range(after+1,after+len(sequence))]
            check(sequence==expected+[(final,"answerer")] and all(w<end for w,r in expected),
                  "unlogged stage, wrong role order or repeated prefix")
        check(counts["calls"]==off["calls"], "incorrect branch calls")
        branches[name] = dict(counts)
        total.update(counts)
        start = stop

    first = proof["rows"][0]
    for k in ("factual","repeat"):
        charge(k,native=first["native"][k])
    for k in ("factual","repeat"):
        charge("read:"+k,probe=first["probes"][k])
    assigned = set()
    for pos,row,z in zip(plan,records,proof["rows"],strict=True):
        w,r = pos["wave"],pos["reader"]
        check(all(type(pos[k]) is int and row[k]==pos[k] for k in KEYS)
              and all(pos[k]==plan[0][k] for k in ("question","seed","rollout","cluster"))
              and row["protocol"]==protocol and pos["draw"]==0 and 1<=w<end and 0<=r<16
              and (w,r) not in assigned, "mismatched position")
        positions[w-1] += 1
        assigned.add((w,r))
        probes = z["probes"]
        for k in ("factual","repeat"):
            check(probes[k]==first["probes"][k] and z["native"][k]==first["native"][k]
                  and row["boards"][k]==records[0]["boards"][k], "intact trajectory charged again or changed")
        called = any(c["action"]==f"wave:{w}:reader:{r}" for g in groups[:offsets[0]["end"]] for c in g)
        posted = any((c["wave"],c["reader"])==(w,r) for c in row["boards"]["factual"])
        check((called or not posted) and row["status"]==("posted" if posted else "unposted" if called else "uncalled"),
              "wrong posting status")
        keys = {"factual","repeat"} | ({"sham","actual"} if posted else set())
        check(set(z["native"])==keys and set(probes)==keys.union(RULES if posted else ()),
              "incomplete branches")
        if not posted:
            continue
        posts[w-1] += 1
        prefix = f"{w}/{r}/"
        pair = ("sham","actual")
        if int(digest([problem,ordinal,w,r])[:2],16)%2:
            pair = pair[::-1]
        for k in pair:
            charge(prefix+k,after=w,native=z["native"][k])
        for k in pair:
            charge(prefix+"read:"+k,probe=probes[k])
        unique = {probes["factual"]["request"]: probes["factual"]}
        for k in RULES:
            p = probes[k]
            if p["request"] in unique:
                check(unique[p["request"]]==p, "wrong reused request")
                reused += 1
            else:
                unique[p["request"]] = p
                charge(prefix+"read:"+k,probe=p)
    check(start==len(groups) and idx==len(offsets), "unbilled requests")
    check(native_requests.isdisjoint(probe_requests), "fixed native request reused for a probe")
    stats = arc["stats"]
    check(stats["submissions"]==list(map(len,groups)) and stats["roles"]==by_role
          and all(stats[k]==total[k] for k in by_role["reader"]), "aggregate cost drift")
    bound, tight = upper(protocol, positions, caps), upper(protocol, posts, caps)
    check(all(total[k]<=tight[k]<=bound[k] for k in bound), "budget exceeded")
    return dict(positions=positions, posted=posts, upper=bound, posted_upper=tight,
                observed=dict(total), branches=branches, static_reused=reused,
                static_charged=5*sum(posts)-reused)
