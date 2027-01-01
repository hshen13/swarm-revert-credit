"""Read-only scoring for the two A13 development protocols.

Use score(rows, keys, protocol="natural") or protocol="fixed_readout_w4".
No generation imports. Reuse only the earlier label-side scoring helpers.
"""
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import re


def previous():
    path = Path(__file__).resolve().parents[1]/"relay52/score.py"
    if sha256(path.read_bytes()).hexdigest()!="779bb46aaca9ecefacca199d0d13cd4422f2216a8512ff4415eb098699a2e17e":
        raise ValueError("relay52 score helper revision mismatch")
    spec = spec_from_file_location("_relay52_scores",path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old = previous()
BRANCHES,KINDS = old.BRANCHES,old.KINDS
NATURAL,FIXED = "natural","fixed_readout_w4"
require,no_labels = old.require,old.no_labels
checked_write,suppression = old.checked_write,old.suppression
parse_answer,digest,norm = old.parse_answer,old.digest,old.norm
validate_calls = old.validate_calls

def fixed_validate(row,k,branch,factual):
    require(row["problem"]==k["id"] and row["episode"]==factual["episode"] and
            type(row["replicate"]) is int and row["replicate"]>=0 and
            row["episode"]==f'I8:A1:16:{k["id"]}:{row["replicate"]}' and
            row["width"]==row["share_count"]==16,"wrong identity or row order")
    require(row["em"] is None and row["f1"] is None,"premature score")
    no_labels({a:b for a,b in row.items() if a not in ("answer","em","f1")})
    audit = row["audit52"]
    mask = suppression(factual,k,branch)
    pair = [k["primary"],k["backup"]]
    require(audit["branch"]==branch and audit["pair"]==pair and audit["suppressed"]==mask,
            "wrong branch or intervention")
    fresh = branch in ("factual","rerun")
    waves = row["waves"]
    require(len(waves)==4,"fixed protocol needs three reader waves and one final answer")
    board = []
    actual = {}
    writes = {}
    for n,wave in enumerate(waves,1):
        readers,answer = wave["readers"],wave["answerer"]
        slots = [w["reader"] for w in readers]
        require(slots==sorted(set(slots)) and all(type(s) is int and 0<=s<16 for s in slots),
                "reader order")
        require(wave["wave"]==n and wave["board_before"]==board,"stale wave or board")
        if n==1:
            require(slots==list(range(16)),"missing initial reader")
        if n<4:
            require(answer is None and wave["final_answerer"] is False,"premature fixed answerer")
            if n==3 and not waves[1]["readers"]:
                require(not readers,"resumed an exhausted frontier")
            if not readers:
                require(all(wave[x] is None for x in ("start","engine_end","task_end")),
                        "empty wave with generation timing")
        else:
            require(not readers and wave["final_answerer"] is True and isinstance(answer,dict) and
                    answer["action"]=="wave:4:answerer" and type(answer["text"]) is str,
                    "fixed answerer must be the sole final action")
            actual[answer["action"]] = answer
        additions = []
        for write in readers:
            s = write["reader"]
            checked_write(write,n,board,additions)
            call = write["call"]
            require(call.get("suppressed",False) is (n==1 and s in mask),"uncommitted mask")
            if n>1 or fresh:
                actual[call["action"]] = call
            writes[n,s] = write
        board.extend(additions)
        require(wave["board"]==board,"incorrect board update")
    parsed = parse_answer(waves[-1]["answerer"]["text"])
    require(row["answer"]==parsed and row["parsable"] is (parsed is not None),"answer parsing")
    trace = audit["first_wave"]
    source = row if fresh else factual
    require(len(trace)==16,"missing first-wave audit entry")
    for slot,meta in enumerate(trace):
        w = writes[1,slot]
        old = source["waves"][0]["readers"][slot]
        oc = old["call"]
        state = "sampled" if fresh else "suppressed" if slot in mask else "fixed"
        require((meta["reader"],meta["action"],meta["state"])==(slot,oc["action"],state) and
                meta["source_call_sha256"]==digest(oc) and meta["source_posted"] is old["posted"] and
                meta["source_check"]==old["check"] and meta["posted"] is w["posted"] and
                meta["check"]==w["check"],"first wave provenance")
        if not fresh:
            require(meta["request_sha256"]==factual["audit52"]["first_wave"][slot]["request_sha256"],
                    "wrong fixed request")
        if slot in mask:
            require(w["call"]==dict(action=oc["action"],text="NONE",suppressed=True),
                    "suppression must not be a generated response")
        else:
            require(w["call"]==oc and w["card"]==old["card"],"altered unsuppressed proposal")
    if k["kind"] in ("same_title","distinct_titles"):
        x,y = [writes[1,s]["card"] or {} for s in pair]
        if x.get("key") and y.get("key"):
            require((norm(x["key"])==norm(y["key"]))==(k["kind"]=="same_title"),
                    "inconsistent source titles")
    validate_calls(audit,actual,factual,row,fresh)
    return writes


def fixed_observations(row,k,writes):
    # The old helper infers a third-wave MORE decision from the length of
    # natural runs. A fixed run never queries that decision, even with readers.
    obs = old.outcomes(row,k,writes)
    second,third = row["waves"][1:3]
    obs.update(early_stop=0,ended_before_wave3=0,wave3_declined_more=0,wave3_more=0,
               wave3_no_frontier=int(not third["readers"]),wave2_no_frontier=int(not second["readers"]),
               third_wave_has_readers=int(bool(third["readers"])),fixed_answerer_called=1)
    return obs



def fixed_batches(part):
    # run() may concatenate several minibatches. Each final readout must
    # cover its entire minibatch in input order, across all seven branches.
    shapes = []
    cursor = 0
    while cursor<len(part):
        first = part[cursor]["audit52"]["calls"][-1]
        size = first["batch_size"]
        require(type(size) is int and 0<size<=len(part)-cursor,"invalid final batch size")
        for i,row in enumerate(part[cursor:cursor+size]):
            calls = row["audit52"]["calls"]
            final = calls[-1]
            require(final["action"]=="wave:4:answerer" and final["position"]==i and
                    final["batch_sha256"]==first["batch_sha256"] and final["batch_size"]==size and
                    all(c["batch"]<final["batch"] for c in calls[:-1]),
                    "misaligned final answer batch")
        shapes.append(size)
        cursor += size
    return shapes


def audit(rows,keys,protocol):
    require(protocol in (NATURAL,FIXED),"specify either natural or fixed_readout_w4")
    require(type(keys) is list and keys and isinstance(rows,dict) and set(rows)==set(BRANCHES),
            "missing assignments or branches")
    n = len(keys)
    groups = {"all":list(range(n))}
    for i,k in enumerate(keys):
        old.validate_key(k)
        groups.setdefault(k["kind"],[]).append(i)
    ids = [k["id"] for k in keys]
    require(len(set(ids))==n and all(not re.search(r"[\s:]",x) for x in ids),"opaque identity")
    for name in BRANCHES:
        part = rows[name]
        require(type(part) is list and [r["problem"] for r in part]==ids,"coverage or order")
        for row in part:
            require(row.get("protocol",NATURAL)==protocol,"incorrect or mixed protocol")
            if protocol==NATURAL:
                waves = row["waves"]
                require(2<=len(waves)<=5 and all(type(w["final_answerer"]) is bool for w in waves),
                        "invalid natural schedule")
                if len(waves) in (2,5):
                    require(waves[-1]["final_answerer"],"natural stopping rule")
    if protocol==NATURAL:
        # Preserve all legacy aggregates exactly, including interpretation of MORE.
        values = old.score(rows,keys)
        values["protocol"] = NATURAL
        return values
    obs = {}
    final_batches = fixed_batches(rows["factual"])
    for name in BRANCHES:
        part = rows[name]
        old.check_batches(part)
        require(fixed_batches(part)==final_batches,"different terminal minibatch membership")
        obs[name] = []
        for i,row in enumerate(part):
            writes = fixed_validate(row,keys[i],name,rows["factual"][i])
            obs[name].append(fixed_observations(row,keys[i],writes))
    return dict(schema=1,n=n,protocol=FIXED,
        groups={name:old.summarize(indices,rows,obs) for name,indices in groups.items()},
        notes=[
            "Every rate and paired contrast uses the full assigned denominator, including uncalled roles.",
            "Correct means an accepted, normalized match by the assigned reader in the designated wave.",
            "For sources the reference is the active ticket, including under misleading assignments.",
            "Linked requires the preceding exact posted value in the recorded trigger list.",
            "An eligible link need not have caused a reader's choice. Forced deletion alone is not success.",
            "Early visible includes heading, posted value and quotation before the assigned wave.",
            "There are three reader waves and one final answer. Empty waves do not count as early stops.",
            "There is no MORE decision. The legacy early_stop, ended_before_wave3, wave3_declined_more "
            "and wave3_more fields are structural zeros. Use wave3_no_frontier for absence of readers.",
            "Rerun resubmits all requests with identical action seeds. Sham fixes the first wave only.",
            "A minus B divides left-only minus right-only by the assigned count."
        ])


def score(rows,keys,*,protocol):
    """Return anonymous branch counts and paired effects without changing the supplied streams."""
    try:
        return audit(rows,keys,protocol)
    except (KeyError,IndexError,AttributeError,TypeError) as exc:
        raise ValueError("incomplete or malformed relay record") from exc

