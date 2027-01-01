"""Read-only, label-side audit of paired A13 development rollouts.

score(rows, keys) returns aggregates only. All branch rates divide by assigned
cases, including absent calls and failures. No model or generator imports.
"""
from collections import Counter,defaultdict
from hashlib import sha256
import json
import re
import string

BRANCHES = ("factual","rerun","sham","drop_primary","drop_backup","drop_both","drop_first_accepted")
KINDS = ("exclusive","same_title","distinct_titles","misleading","unrelated")
ROLES = ("primary","backup","mediator","terminal")
REMOVE_PUNCT = str.maketrans("","",string.punctuation)
FORBIDDEN = {"em","f1","gold","gold_answer","gold_answers","label","labels","truth","ground_truth",
             "target","targets","answer","answers","answer_key","expected_answer","answer_aliases",
             "aliases","support","supporting","supporting_facts","kind","solution","correct","correctness",
             "reference","references","mid","entry","backup_entry","primary","backup","mediator","terminal",
             "primary_newer","primary_date","backup_date","off_route","customer","answer_flag","is_correct",
             "x","y","z","p","q","i"}
CHECKS = {"posted","none","format","duplicate_pair","duplicate_value","duplicate_reader_value",
          "sentence_not_located","value_equals_key"}


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,
                              allow_nan=False).encode()).hexdigest()


def norm(text):
    if text is None:
        return ""
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",text.lower().translate(REMOVE_PUNCT)).split())


def parse_answer(text):
    text = text.strip()
    if not re.fullmatch(r"ANSWER:[ \t]*\S[^\r\n]*",text,flags=re.I):
        return None
    text = re.sub(r"<\|channel>thought.*?<channel\|>","",text.rsplit("</think>",1)[-1],flags=re.S)
    tagged = re.findall(r"(?im)^[ \t]*(?:\*\*)?(?:final )?answer[ \t]*:(?:\*\*)?[ \t]*(.+)$",text)
    return (tagged[-1].strip().strip("*").strip() or None) if tagged else None


def no_labels(node):
    if isinstance(node,dict):
        require(not ({str(k).lower() for k in node}&FORBIDDEN),"label or role field in rollout")
        for value in node.values():
            no_labels(value)
    elif isinstance(node,(list,tuple)):
        for value in node:
            no_labels(value)


def validate_key(k):
    require(isinstance(k,dict) and set(ROLES+("id","kind","x","y","z","i","p","q","mid","entry",
            "answer","off_route","backup_entry"))<=set(k),"incomplete score key")
    require(type(k["id"]) is str and k["id"].strip() and k["kind"] in KINDS,"bad identity or condition")
    slots = [k[r] for r in ROLES]
    require(len(set(slots))==4 and all(type(j) is int and 0<=j<16 for j in slots),"role slots")
    i,p,q = k["i"],k["p"],k["q"]
    require(type(i) is int and 0<=i<3 and all(len(v)==3 and set(v)=={0,1,2} and
            all(type(x) is int for x in v) for v in (p,q)),"bad path")
    codes = [v for field in ("x","y","z") for v in k[field]]+[k["off_route"]]
    require(all(len(k[f])==3 for f in ("x","y","z")) and all(type(v) is str and norm(v) for v in codes)
            and len(set(map(norm,codes)))==10,"ambiguous codebook")
    require((k["entry"],k["mid"],k["answer"])==(k["x"][i],k["y"][p[i]],k["z"][q[p[i]]]),
            "wrong scored path")
    ok = {"exclusive":{None},"unrelated":{k["off_route"]},"same_title":{k["entry"]},
          "distinct_titles":{k["entry"]},"misleading":set(k["x"])-{k["entry"]}}
    require(k["backup_entry"] in ok[k["kind"]],"backup inconsistent with condition")


def checked_write(w,number,before,accepted):
    slot = w["reader"]
    call = w["call"]
    require(w["share"]==slot and w["used"] is True and call["action"]==f"wave:{number}:reader:{slot}"
            and type(call["text"]) is str and w["check"] in CHECKS
            and w["posted"] is (w["check"]=="posted"),"reader status")
    triggers = w["triggers"]
    previous = list(dict.fromkeys(c["value"] for c in before
                     if c["wave"]==number-1 and c["reader"]!=slot))
    require(isinstance(triggers,list) and (bool(triggers)==(number>1)) and
            triggers==[s for s in previous if s in triggers],"trigger not supported by prior wave")
    text = call["text"].strip()
    value = re.fullmatch(r"VALUE:[ \t]*([^|\r\n]+)",text)
    if text=="NONE" or not value or not value[1].strip():
        require(w["check"]==("none" if text=="NONE" else "format") and w["card"] is None,
                "malformed proposal status")
        return
    c = w["card"]
    require(c and c["reader"]==slot and c["value"]==value[1].strip(),"invalid proposal")
    v = norm(c["value"])
    if any(norm(x["value"])==v for x in before):
        require(w["check"]=="duplicate_value","old value allowed through")
        return
    if w["check"]=="sentence_not_located":
        return
    title = norm(c["key"])
    if title==v:
        require(w["check"]=="value_equals_key","title copied as value")
        return
    require(v and v in norm(c["sentence"]),"unsupported value")
    earlier = before+accepted
    blocked = any(norm(x["key"])==title and norm(x["value"])==v for x in earlier)
    repeated = any(x["reader"]==slot and norm(x["value"])==v for x in earlier)
    status = "duplicate_pair" if blocked else "duplicate_reader_value" if repeated else "posted"
    require(w["check"]==status,"admission order or duplicate mismatch")
    if w["posted"]:
        accepted.append(dict(c,share=slot,wave=number))


def suppression(factual,k,branch):
    a,b = k["primary"],k["backup"]
    accepted = [w["reader"] for w in factual["waves"][0]["readers"]
                if w["reader"] in (a,b) and w["posted"]]
    return {"drop_primary":[a],"drop_backup":[b],"drop_both":sorted([a,b]),
            "drop_first_accepted":accepted[:1]}.get(branch,[])


def validate(row,k,branch,factual):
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
    require(2<=len(waves)<=5,"invalid wave count")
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
        last = n==len(waves)
        require(last==(not slots) and (answer is not None)==(last or n>=3) and
                (not wave["final_answerer"] or last),"inconsistent stopping")
        if answer is not None:
            require(answer["action"]==f"wave:{n}:answerer" and isinstance(answer["text"],str),
                    "invalid answer action")
            if not last:
                require(answer["text"].strip()=="MORE","continued after answer")
            elif not wave["final_answerer"]:
                require(answer["text"].strip()!="MORE","nonfinal request terminated with MORE")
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


def validate_calls(audit,actual,factual,row,fresh):
    calls = audit["calls"]
    original = {x["action"]:x for x in factual["audit52"]["calls"]}
    require(len(calls)==len(actual)==len({x["action"] for x in calls}) and
            set(actual)=={x["action"] for x in calls},"missing or additional generation")
    for meta in calls:
        name = meta["action"]
        used = actual[name]
        reply = meta["response"]
        require(all(re.fullmatch("[0-9a-f]{64}",meta[k]) for k in ("request_sha256","batch_sha256")) and
                0<=meta["position"]<meta["batch_size"] and meta["batch"]>=0,"request audit")
        require(reply["text"]==used["text"] and all(reply.get(k,v)==v for k,v in
                (("action",name),("seed",meta["seed"]),("cap",meta["cap"]),("problem",row["problem"]),
                 ("episode",row["episode"]))) and all(used.get(k,v)==v for k,v in reply.items()),
                "response mismatch")
        if name in original:
            require(all(meta[k]==original[name][k] for k in ("seed","cap","adapter")),"seed or policy drift")
        if name.startswith("wave:1:"):
            slot = int(name.rsplit(":",1)[-1])
            require(fresh and meta["request_sha256"]==original[name]["request_sha256"]==
                    audit["first_wave"][slot]["request_sha256"],"first request drift")


def classify(w,expected):
    if not w:
        return "uncalled"
    if w["call"].get("suppressed"):
        return "suppressed"
    if not w["posted"]:
        return {"none":"abstain","format":"malformed"}.get(w["check"],"rejected")
    return "correct" if expected and norm(w["card"]["value"])==norm(expected) else "other"


def posted(w):
    return w["card"]["value"] if w and w["posted"] else None


def outcomes(row,k,writes):
    w = row["waves"]
    b = w[-1]["board"]
    roles = (("primary",1,k["entry"]),("backup",1,k["entry"]),
             ("mediator",2,k["mid"]),("terminal",3,k["answer"]))
    obs = {}
    status = {}
    at = {}
    for r,n,target in roles:
        at[r] = writes.get((n,k[r]))
        status[r] = classify(at[r],target)
        for label in ("uncalled","suppressed","abstain","malformed","rejected","correct","other"):
            obs[r+"_"+label] = status[r]==label
        obs[r+"_posted"] = posted(at[r]) is not None
        obs[r+"_called"] = status[r] not in ("uncalled","suppressed")
    m,t = at["mediator"],at["terminal"]
    ok = [s for s in ("primary","backup") if status[s]=="correct"]
    obs["source_triggered_mid"] = obs["mediator_correct"] and any(posted(at[s]) in m["triggers"] for s in ok)
    obs["both_correct_rounds"] = obs["mediator_correct"] and obs["terminal_correct"]
    obs["linked_mid_terminal"] = obs["both_correct_rounds"] and posted(m) in t["triggers"]
    obs["linked_all"] = obs["linked_mid_terminal"] and obs["source_triggered_mid"]
    obs["em"] = norm(row["answer"])==norm(k["answer"])
    obs["linked_all_and_em"] = obs["linked_all"] and obs["em"]
    obs["unparsed"] = not row["parsable"]
    obs["early_stop"] = len(w)<=3
    obs["ended_before_wave3"] = len(w)<3
    obs["wave3_no_frontier"] = len(w)==3 and w[2]["final_answerer"]
    obs["wave3_declined_more"] = len(w)==3 and not w[2]["final_answerer"]
    obs["wave3_more"] = len(w)>3
    obs["mask_empty"] = not row["audit52"]["suppressed"]
    obs["any_generation_cut"] = any(c["response"].get("finish")=="length" for c in row["audit52"]["calls"])
    obs["final_cut"] = w[-1]["answerer"].get("finish")=="length"
    for name,num,label in (("mid",2,k["mid"]),("answer",3,k["answer"])):
        early = [c for c in b if c["wave"]<num]
        obs["early_"+name+"_value"] = any(norm(c["value"])==norm(label) for c in early)
        obs["early_"+name+"_visible"] = any(norm(label) in norm(" ".join(
            (c["key"],c["value"],c["sentence"]))) for c in early)
    obs["linked_all_no_early_exposure"] = obs["linked_all"] and not (
        obs["early_mid_visible"] or obs["early_answer_visible"])
    obs["em_without_link"] = obs["em"] and not obs["linked_all"]
    obs["em_no_early_exposure"] = obs["em"] and not (
        obs["early_mid_visible"] or obs["early_answer_visible"])
    obs["misleading_backup_posted"] = (k["kind"]=="misleading" and
            norm(posted(at["backup"]))==norm(k["backup_entry"]))
    obs["no_source_post"] = not (obs["primary_posted"] or obs["backup_posted"])
    obs["no_entry_from_sources"] = not ok
    return {name:int(value) for name,value in obs.items()}


PAIRS = (("factual","rerun"),("factual","sham"),
         *((a,b) for a in ("factual","sham") for b in BRANCHES[3:]),
         ("drop_primary","drop_both"),("drop_backup","drop_both"))
METRICS = ("mediator_correct","terminal_correct","linked_mid_terminal","linked_all",
           "linked_all_no_early_exposure","em","linked_all_and_em","early_stop","unparsed")


def comparison(left,right,obs_l,obs_r):
    def replies(row):
        return {c["action"]:(c["request_sha256"],c["response"]["text"]) for c in row["audit52"]["calls"]}
    a,b = replies(left),replies(right)
    common = set(a)&set(b)
    same_input = [s for s in common if a[s][0]==b[s][0]]
    c = dict(final_text_changed=left["waves"][-1]["answerer"]["text"]!=right["waves"][-1]["answerer"]["text"],
             parsed_answer_changed=norm(left["answer"])!=norm(right["answer"]),
             first_board_changed=left["waves"][0]["board"]!=right["waves"][0]["board"],
             final_board_changed=left["waves"][-1]["board"]!=right["waves"][-1]["board"],
             different_stop_wave=len(left["waves"])!=len(right["waves"]),
             any_matching_request_reply_changed=any(a[s][1]!=b[s][1] for s in same_input),
             any_matching_request=bool(same_input))
    result = {k:int(v) for k,v in c.items()}
    for k in METRICS:
        result[k+"_left_only"] = int(obs_l[k]>obs_r[k])
        result[k+"_right_only"] = int(obs_l[k]<obs_r[k])
    return result


def summarize(indices,rows,obs):
    n = len(indices)
    out = dict(n=n,branches={},paired={})
    for arm in BRANCHES:
        values = Counter()
        for i in indices:
            values.update(obs[arm][i])
        out["branches"][arm] = dict(n=n,counts=dict(values),
            rates={k:v/n for k,v in values.items()},actual_calls=sum(len(rows[arm][i]["audit52"]["calls"]) for i in indices))
    for a,b in PAIRS:
        totals = Counter()
        for i in indices:
            totals.update(comparison(rows[a][i],rows[b][i],obs[a][i],obs[b][i]))
        diff = {k:(totals[k+"_left_only"]-totals[k+"_right_only"])/n for k in METRICS}
        out["paired"][a+"_minus_"+b] = dict(n=n,counts=dict(totals),delta=diff)
    return out


def check_batches(part):
    by_hash = defaultdict(list)
    for row in part:
        for call in row["audit52"]["calls"]:
            by_hash[call["batch_sha256"]].append(call)
    for h,batch in by_hash.items():
        ordered = sorted(batch,key=lambda c:c["position"])
        require(len({c["batch"] for c in batch})==1 and
                all(x["batch_size"]==len(batch) and x["position"]==i for i,x in enumerate(ordered)) and
                digest([m["request_sha256"] for m in ordered])==h,"incomplete or altered request batch")


def audit(rows,keys):
    require(type(keys) is list and keys and isinstance(rows,dict) and set(rows)==set(BRANCHES),
            "empty assignments or missing branch")
    n = len(keys)
    groups = {"all":list(range(n))}
    for i,k in enumerate(keys):
        validate_key(k)
        groups.setdefault(k["kind"],[]).append(i)
    ids = [k["id"] for k in keys]
    require(len(set(ids))==n and all(not re.search(r"[\s:]",x) for x in ids),"repeated or invalid opaque id")
    observations = {}
    for arm in BRANCHES:
        part = rows[arm]
        require(type(part) is list and [r["problem"] for r in part]==ids,"assignment order or coverage")
        check_batches(part)
        observations[arm] = []
        for i,row in enumerate(part):
            parsed = validate(row,keys[i],arm,rows["factual"][i])
            observations[arm].append(outcomes(row,keys[i],parsed))
    return dict(schema=1,n=n,groups={k:summarize(idx,rows,observations) for k,idx in groups.items()},
        notes=[
            "All binary rates and paired differences use the full assigned denominator per group.",
            "Correct means a normalized match in an accepted post at the designated slot and wave.",
            "For sources the reference is the active ticket, including under misleading assignments.",
            "Linked means the previous accepted raw value appears in the recorded next-wave trigger list.",
            "Trigger paths record eligibility. Neither eligibility nor removing more posts proves causal use.",
            "Early visible includes the heading, value and quoted sentence before the designated wave.",
            "Early stop includes all episodes with no wave-three reader action.",
            "Rerun resubmits all requests with the same action seeds. Sham reuses wave one only.",
            "A minus B uses left-only minus right-only, divided by the assigned count. No independence claim."
        ])


def score(rows,keys):
    """Return anonymous aggregate counts. Only read the caller's objects."""
    try:
        return audit(rows,keys)
    except (KeyError,IndexError,AttributeError,TypeError) as e:
        raise ValueError("incomplete or malformed relay record") from e

