"""Seven paired A13 executions on unlabelled, opaque items.

Use the unmodified A13 run_batch API with exactly the same label, order,
ordinal and action seeds. The engine receives only the original Requests.
In the five fixed-first-wave branches, the first wave is adjudicated again
and all later requests go through the engine. No reader is excluded.
"""
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json

WIDTH = 16
BRANCHES = ("factual","rerun","sham","drop_primary","drop_backup","drop_both","drop_first_accepted")
FRESH = ("factual","rerun")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,
                             separators=(",",":")).encode()).hexdigest()


def scope(items, pairs, ordinal, train_answerer):
    check(type(ordinal) is int and ordinal >= 0 and type(train_answerer) is bool,
          "invalid replicate or answerer setting")
    check(len(items)==len(pairs),"missing reader pair")
    by_id = {}
    for item,pair in zip(items,pairs,strict=True):
        key = item.id
        check(type(key) is str and key and ":" not in key and not any(c.isspace() for c in key)
              and key not in by_id, "require unique opaque identifiers")
        task = item.policy_input()
        for obj in (item,task):
            check(not any(getattr(obj,k,None) for k in ("answers","answer","supporting","reference")),
                  "label-bearing item")
        hands = task.policy_evidence_indices(WIDTH)
        check(task.id == key and len(task.evidence)==WIDTH and len(hands)==WIDTH and
              all(len(h)==1 for h in hands) and sorted(h[0] for h in hands)==list(range(WIDTH)),
              "invalid visible task")
        check(isinstance(pair,(list,tuple)) and len(pair)==2 and
              all(type(x) is int and 0<=x<WIDTH for x in pair) and pair[0]!=pair[1], "invalid pair")
        by_id[key] = tuple(pair)
    return by_id


class Capture:
    """One log per execution. A batch digest covers all requests in submission order."""
    def __init__(self,engine,keys,ordinal,train_answerer):
        self.engine = engine
        self.keys = keys
        self.ordinal = ordinal
        self.train_answerer = train_answerer
        self.calls = defaultdict(list)
        self.seen = set()
        self.batch = 0

    def generate(self,requests):
        pending = []
        for req in requests:
            name = req.problem, req.action
            check(req.problem in self.keys and name not in self.seen and
                  req.episode == f"I8:A1:{WIDTH}:{req.problem}:{self.ordinal}", "unexpected request")
            self.seen.add(name)
            answering = req.action.endswith(":answerer")
            check(req.adapter == (not answering or self.train_answerer), "adapter role changed")
            pending.append(dict(request_sha256=digest(asdict(req)), batch=self.batch, position=len(pending),
                                batch_size=len(requests), action=req.action, seed=req.seed,
                                cap=req.cap, adapter=req.adapter))
        batch_hash = digest([x["request_sha256"] for x in pending])
        # No relabelling, seed changes, serial calls, filtering or prompt editing.
        results = list(self.engine.generate(requests))
        check(len(results)==len(requests),"incomplete engine submission")
        for req,meta,reply in zip(requests,pending,results,strict=True):
            for k in ("action","seed","cap","problem","episode"):
                if k in reply:
                    check(reply[k]==getattr(req,k),"response out of order or request metadata changed")
            # req.adapter permits LoRA. reply["adapter"] reports actual use,
            # which is False on unadapted engines even for eligible requests.
            if "adapter" in reply:
                check(type(reply["adapter"]) is bool and (req.adapter or not reply["adapter"]),
                      "adapter used on a frozen request or malformed adapter flag")
            check(isinstance(reply.get("text"),str),"missing engine text")
            meta.update(batch_sha256=batch_hash,response=deepcopy(reply))
            self.calls[req.problem].append(meta)
        self.batch += 1
        return results


def suppress(branch,pair,original):
    if branch=="drop_first_accepted":
        first = next((x["reader"] for x in original["readers"] if x["posted"] and x["reader"] in pair),None)
        return [] if first is None else [first]
    if branch=="drop_both":
        return sorted(pair)
    if branch=="drop_primary":
        return [pair[0]]
    if branch=="drop_backup":
        return [pair[1]]
    return []


def intervention(original, suppressed):
    """The frozen generator needs start/end for internal bookkeeping.
    These transient fields are discarded. NONE is a forced action, not a sample.
    """
    readers = []
    for source in original["readers"]:
        slot = source["reader"]
        previous = source["call"]
        call = deepcopy(previous)
        if slot in suppressed:
            call = dict(action=previous["action"],text="NONE",start=previous["start"],end=previous["start"])
        readers.append(dict(reader=slot,call=call))
    return dict(wave=1,board_before=[],readers=readers)


def finish(row,base,branch,pair,masked,calls):
    fresh = branch in FRESH
    waves = row["waves"]
    check(row["em"] is None and row["f1"] is None and len(waves)>1, "unexpected scored or short execution")
    first = waves[0]
    check(first["wave"]==1 and not first["board_before"] and first["answerer"] is None and
          [r["reader"] for r in first["readers"]]==list(range(WIDTH)), "wrong initial admission inventory")
    origin = row if fresh else base
    source_calls = calls if fresh else base["audit52"]["calls"]
    ref = {m["action"]:m for m in source_calls}
    manifest = []
    for slot,(entry,old) in enumerate(zip(first["readers"],origin["waves"][0]["readers"],strict=True)):
        action = f"wave:1:reader:{slot}"
        before = old["call"]
        check(before["action"]==entry["call"]["action"]==action, "initial call misalignment")
        if slot in masked:
            check(entry["check"]=="none" and not entry["posted"] and entry["card"] is None and
                  entry["call"]["text"]=="NONE", "suppression failed")
            entry["call"] = dict(action=action,text="NONE",suppressed=True)
            state = "suppressed"
        else:
            check(entry["call"]==before,"a fixed proposal changed")
            state = "sampled" if fresh else "fixed"
        manifest.append(dict(reader=slot, action=action, state=state,
                             request_sha256=ref[action]["request_sha256"],source_call_sha256=digest(before),
                             source_posted=old["posted"],source_check=old["check"],
                             posted=entry["posted"],check=entry["check"]))
    if not fresh:
        if not masked:
            check(first["board"]==base["waves"][0]["board"] and
                  first["readers"]==base["waves"][0]["readers"],"unmodified replay drift")
        # Historical timestamps in reused reader calls refer to the factual
        # execution. A forced first wave consumed no fresh generation time.
        first.update(start=None,engine_end=None,task_end=None)
        row["seconds"] = max(0.,waves[-1]["task_end"]-waves[1]["start"])
        row["engine_seconds"] = max(0.,waves[-1]["engine_end"]-waves[1]["start"])
    check(len(calls)>0,"terminal call missing")
    actual = {m["action"]:m for m in calls}
    used = set()
    for wave in waves[0 if fresh else 1:]:
        records = [x["call"] for x in wave["readers"]]
        if wave["answerer"] is not None:
            records.append(wave["answerer"])
        for sample in records:
            name = sample["action"]
            check(name in actual and name not in used and sample["text"]==actual[name]["response"]["text"],
                  "logged call is not the response used by A13")
            used.add(name)
    check(used==set(actual) and len(calls)==len(actual), "unaccounted generation")
    if base is not None:
        previous = {x["action"]:x for x in base["audit52"]["calls"]}
        for name,m in actual.items():
            if name in previous:
                check(m["seed"]==previous[name]["seed"],"action seed drift")
            if name.startswith("wave:1:"):
                check(fresh and m["request_sha256"]==previous[name]["request_sha256"],"initial prompt drift")
    row["audit52"] = dict(branch=branch,pair=list(pair),suppressed=masked,
                          first_wave=manifest,calls=calls)


def run(api, engine, items, pairs, *, ordinal=0, train_answerer=False):
    """Return branch -> rows in the original item order.

    pairs contain actual (primary, backup) reader indices, after the deal.
    train_answerer controls the answerer Request adapter flag, never LoRA
    loading. The caller must load the intended engine/checkpoint. An upstream
    generation failure propagates. No failed task is dropped or resampled.
    """
    items,pairs = list(items),list(pairs)
    slots = scope(items,pairs,ordinal,train_answerer)
    out = {b:[] for b in BRANCHES}
    if not items:
        return out
    for branch in BRANCHES:
        tracker = Capture(engine,slots,ordinal,train_answerer)
        indexed,masks = [],[]
        for i,item in enumerate(items):
            options = dict(train_answerer=train_answerer,triggered_relay=True,initial_board=(),
                           score_outcome=False)
            masked = []
            if branch not in FRESH:
                original = out["factual"][i]["waves"][0]
                masked = suppress(branch,slots[item.id],original)
                options["edited_wave"] = intervention(original,masked)
            masks.append(masked)
            indexed.append((item,ordinal,options))
        rows = api.run_batch(tracker,indexed,WIDTH)
        check([x["problem"] for x in rows]==[item.id for item in items],"row order changed")
        for i,row in enumerate(rows):
            check(row["replicate"]==ordinal,"incorrect replicate")
            base = None if branch=="factual" else out["factual"][i]
            finish(row,base,branch,slots[row["problem"]],masks[i],tracker.calls[row["problem"]])
        out[branch] = rows
    return out
