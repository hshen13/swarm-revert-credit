"""Pure Python numerical audit of fixed, label-free teacher-forced probes.

The manifest is externally committed. Each backend returns one ordered list
of the same manifest fields plus adapter (effective bool) and logp (natural
log probabilities, one per prescribed completion token). The all-on arm
includes answerers as a positive control only. Production routing never
adapts them. No tokenizer, model, files, raw token IDs or task text required.
"""
from hashlib import sha256
import json
from math import fsum, isfinite
import re

ROLES = ("source","other","answerer")
ROUTES = ("mix","inverse","readers")
VLLM = ("off","on",*ROUTES)
RUNS = ("hf_off","hf_on",*VLLM,*(x+"_repeat" for x in VLLM))
FIELDS = ("request_id","role","slot","source_slots","prompt_tokens","completion_tokens",
          "prompt_sha256","completion_sha256")

# Fixed engineering tolerances in nats per target token. The 0.02 parity
# limit follows the earlier A42 comparison. Other cutoffs are proposed
# conservative acceptance rules, not estimated from model outputs.
PARITY = .02
MIN_SIGNAL = .001
REPEAT_MULTIPLE = 8
CONTRAST_FRACTION = .35
ROUTE_FRACTION = .20
MIN_DISTINCT = 8
N_REQUESTS = 64


def digest(value):
    b = json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
    return sha256(b).hexdigest()


def check(ok,message):
    if not ok:
        raise ValueError(message)


def enabled(name,row):
    """Expected flag, independent of each backend's reported actual flag."""
    check(name in RUNS and row["role"] in ROLES,"unknown policy or role")
    condition = name.removesuffix("_repeat")
    return (condition in ("on","hf_on") or
            condition=="mix" and row["role"]=="source" or
            condition=="inverse" and row["role"]=="other" or
            condition=="readers" and row["role"]!="answerer")


def policy():
    return dict(schema=1,runs=list(RUNS),requests=N_REQUESTS,roles=list(ROLES),
                active_roles={name:[r for r in ROLES if enabled(name,dict(role=r))] for name in RUNS},
                unit="nats per target token",parity_mae=PARITY,min_signal=MIN_SIGNAL,
                repeat_multiple=REPEAT_MULTIPLE,max_contrast_fraction=CONTRAST_FRACTION,
                max_route_fraction=ROUTE_FRACTION,min_distinct_per_role=MIN_DISTINCT,
                min_distinct_witnesses_per_role=MIN_DISTINCT//2,min_witness_fraction=.5)


def validate_manifest(rows,manifest_sha256):
    check(type(rows) is list and len(rows)==N_REQUESTS,"wrong fixed request count")
    check(digest(rows)==manifest_sha256,"ordered probe manifest changed")
    seen = set()
    distinct = {role:set() for role in ROLES}
    for i,row in enumerate(rows):
        check(type(row) is dict and set(row)==set(FIELDS),f"manifest fields at {i}")
        name = row["request_id"]
        check(type(name) is str and name.strip()==name and name and name not in seen,
              f"invalid or repeated request ID at {i}")
        seen.add(name)
        pair,slot = row["source_slots"],row["slot"]
        check(type(pair) is list and len(pair)==2 and pair[0]!=pair[1] and
              all(type(s) is int and 0<=s<16 for s in pair),f"invalid source slots at {i}")
        check(slot is None or type(slot) is int and 0<=slot<16,f"invalid reader at {i}")
        role = "answerer" if slot is None else "source" if slot in pair else "other"
        check(row["role"]==role,f"role and assigned slots disagree at {i}")
        for kind in ("prompt","completion"):
            count,h = row[kind+"_tokens"],row[kind+"_sha256"]
            check(type(count) is int and count>0 and type(h) is str and re.fullmatch("[0-9a-f]{64}",h),
                  f"invalid {kind} size or hash at {i}")
        check(row["prompt_tokens"]+row["completion_tokens"]<=40960,f"context overflow at {i}")
        distinct[role].add((row["prompt_sha256"],row["completion_sha256"]))
    for role in ROLES:
        check(len(distinct[role])>=MIN_DISTINCT,f"insufficient distinct probes for {role}")


def validate(manifest,runs,manifest_sha256):
    validate_manifest(manifest,manifest_sha256)
    check(type(runs) is dict and set(runs)==set(RUNS),"missing or extra numerical runs")
    for name in RUNS:
        rows = runs[name]
        check(type(rows) is list and len(rows)==len(manifest),f"missing or extra requests in {name}")
        for i,(item,row) in enumerate(zip(manifest,rows,strict=True)):
            check(type(row) is dict and set(row)==set(FIELDS)|{"adapter","logp"},
                  f"unexpected row fields in {name} at {i}")
            check(digest(item)==digest({k:row[k] for k in FIELDS}),
                  f"changed order, role, token lengths or hashes in {name} at {i}")
            check(row["adapter"] is enabled(name,item),f"wrong effective adapter in {name} at {i}")
            values = row["logp"]
            check(type(values) is list and len(values)==item["completion_tokens"],
                  f"missing or extra token scores in {name} at {i}")
            check(all(type(x) in (int,float) and isfinite(x) and x<=0 for x in values),
                  f"invalid token log probabilities in {name} at {i}")


def error(a,b):
    return fsum(abs(x-y) for x,y in zip(a,b,strict=True))/len(a)


def delta(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]


def summarize(values,counts):
    """Equal-request weighting plus pooled-token weighting, both using every probe."""
    return dict(request_mae=fsum(values)/len(values),
                token_mae=fsum(x*n for x,n in zip(values,counts,strict=True))/sum(counts),
                max_request_mae=max(values))


def paired_modes(name):
    return (name,name+"_repeat")


def probe(i,item,runs):
    scores = {name:runs[name][i]["logp"] for name in RUNS}
    reference = delta(scores["hf_on"],scores["hf_off"])
    signal = error(scores["hf_on"],scores["hf_off"])
    parity = {name:error(scores[name],scores["hf_on" if enabled(name,item) else "hf_off"])
              for name in RUNS if name in VLLM or name.endswith("_repeat")}
    repeat = {name:error(scores[name],scores[name+"_repeat"]) for name in VLLM}
    # Compare both independent repeats to both endpoints. Averaging signed
    # changes before taking absolute values would hide swapped tokens.
    pairs = [(on,off) for on in paired_modes("on") for off in paired_modes("off")]
    separation = min(error(scores[on],scores[off]) for on,off in pairs)
    contrast = max(error(delta(scores[on],scores[off]),reference) for on,off in pairs)
    jitter = max(repeat["on"],repeat["off"])
    # Select witnesses from controls alone. No mixed-policy outputs enter
    # this definition, so a routing failure cannot erase its own witness.
    bound = max(MIN_SIGNAL,REPEAT_MULTIPLE*jitter)
    witness = min(signal,separation)>=bound and contrast<=CONTRAST_FRACTION*signal
    routes = {}
    for name in ROUTES:
        expected,opposite = (("on","off") if enabled(name,item) else ("off","on"))
        active = paired_modes(name)
        target = max(error(scores[m],scores[x]) for m in active for x in paired_modes(expected))
        other = min(error(scores[m],scores[x]) for m in active for x in paired_modes(opposite))
        routes[name] = dict(target=target,opposite=other)
    return dict(signal=signal,separation=separation,contrast=contrast,jitter=jitter,
                parity=parity,repeat=repeat,routes=routes,witness=witness)


def assess(scope,manifest,probes,indices):
    rows = [probes[i] for i in indices]
    counts = [manifest[i]["completion_tokens"] for i in indices]
    witnesses = [i for i in indices if probes[i]["witness"]]
    distinct = {(manifest[i]["prompt_sha256"],manifest[i]["completion_sha256"]) for i in witnesses}
    failures,uncertain = set(),set()
    def summary(fn):
        return summarize([fn(r) for r in rows],counts)
    controls = {k:summary(lambda r:r[k]) for k in ("signal","separation","contrast","jitter")}
    parity = {name:summary(lambda r:r["parity"][name]) for name in rows[0]["parity"]}
    repeat = {name:summary(lambda r:r["repeat"][name]) for name in VLLM}
    routes = {}
    for name in ROUTES:
        bad = []
        for i in witnesses:
            p = probes[i]
            target = p["routes"][name]["target"]
            opposite = p["routes"][name]["opposite"]
            if target>ROUTE_FRACTION*p["separation"] or opposite<=3*target:
                bad.append(i)
        if bad:
            failures.add(name+".wrong_endpoint")
        routes[name] = dict(target=summary(lambda r:r["routes"][name]["target"]),
                            opposite=summary(lambda r:r["routes"][name]["opposite"]),
                            failed_request_indices=bad)
    if 2*len(witnesses)<len(rows) or len(distinct)<MIN_DISTINCT//2:
        uncertain.add("insufficient_distinct_witnesses")
    for metric in ("request_mae","token_mae"):
        for k,value in parity.items():
            if value[metric]>PARITY:
                failures.add(k+".hf_parity")
        for k,value in repeat.items():
            if value[metric]>PARITY:
                failures.add(k+".repeatability")
        hf = controls["signal"][metric]
        live = controls["separation"][metric]
        noise = controls["jitter"][metric]
        if hf<MIN_SIGNAL:
            uncertain.add("weak_hf_reference")
            continue
        if hf<REPEAT_MULTIPLE*noise:
            uncertain.add("noisy_endpoint_repeats")
            continue
        if controls["contrast"][metric]>CONTRAST_FRACTION*hf:
            failures.add("wrong_signed_activation")
        if live<MIN_SIGNAL or live<REPEAT_MULTIPLE*noise:
            uncertain.add("weak_or_unstable_serving_response")
            continue
        for k,route in routes.items():
            target = route["target"][metric]
            if target>ROUTE_FRACTION*live or route["opposite"][metric]<=3*target:
                failures.add(k+".routing_error")
            if REPEAT_MULTIPLE*repeat[k][metric]>min(hf,live):
                uncertain.add(k+".unstable_repeats")
    return dict(scope=scope,n=len(rows),tokens=sum(counts),witnesses=len(witnesses),
                distinct_witnesses=len(distinct),witness_indices=witnesses,
                controls=controls,parity=parity,repeat=repeat,routes=routes,
                failures=sorted(failures),inconclusive=sorted(uncertain))


def audit(manifest,runs,*,manifest_sha256):
    """Reject malformed input. Return pass, fail, or inconclusive for valid arrays.

    Supply the precommitted SHA independently. The all-on control deliberately
    activates the answerer. The three deployment routes always leave it off.
    Role and global gates must all pass. No requests are discarded.
    """
    validate(manifest,runs,manifest_sha256)
    probes = [probe(i,q,runs) for i,q in enumerate(manifest)]
    groups = {}
    for role in (*ROLES,"all"):
        indices = [i for i,q in enumerate(manifest) if role=="all" or q["role"]==role]
        groups[role] = assess(role,manifest,probes,indices)
    failures = [k+"."+s for k,v in groups.items() for s in v["failures"]]
    uncertain = [k+"."+s for k,v in groups.items() for s in v["inconclusive"]]
    status = "fail" if failures else "inconclusive" if uncertain else "pass"
    return dict(passed=status=="pass",status=status,failures=failures,inconclusive=uncertain,
                policy=policy(),policy_sha256=digest(policy()),manifest_sha256=manifest_sha256,
                runs_sha256=digest(runs),groups=groups)
