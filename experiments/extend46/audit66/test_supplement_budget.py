"""Synthetic A13 accounting checks. No model, external examples, labels or checkpoints."""
from collections import Counter
from copy import deepcopy
import json
import unittest

from supplement_budget import audit, digest, one_wave as w, TOKENS
from test_one_wave import double
from test_replay_edges import cases
from test_bound import Live, Scripted, Tokenizer


def recount(args, extra, **pins):
    _, _, _, plan, _, rows, blob = args
    return audit(plan, rows, blob, extra, base_seal=pins.get("base", digest(blob)),
                 extra_seal=pins.get("extra_pin", digest(extra)))


def reread(args, extra):
    saved = json.loads(json.dumps(extra, allow_nan=False))
    if w._block(*args, saved=saved, seal=digest(extra)) != extra:
        raise ValueError("fixture replay mismatch")
    return recount(args, saved)


def reseal(extra):
    arc = extra["calls"]
    arc["sha256"] = digest({k:v for k,v in arc.items() if k != "sha256"})


class Accounting(unittest.TestCase):
    def test_scripted_inventory(self):
        total = Counter()
        for m, (api, view, plan, protocol, rows, base), pin in cases():
            args = api, Tokenizer(), view, plan, protocol, rows, base
            engine = Live("reader", predict=Scripted().predict)
            extra = w._block(*args, engine=engine)
            bill = reread(args, extra)
            self.assertEqual(digest(base), pin)
            calls = [c for g in extra["calls"]["groups"] for c in g]
            self.assertEqual(bill["new"], len(engine.calls))
            self.assertEqual(bill["new"], len(calls))
            self.assertEqual(bill["new"]+bill["reused"], 2*sum(r["status"] == "posted" for r in rows))
            self.assertEqual(bill["upper"]["calls"], (4 if protocol == "natural" else 2)*m)
            for field in TOKENS:
                self.assertEqual(bill[field], sum(c[field] for c in calls))
            total.update(blocks=1, new=bill["new"], reused=bill["reused"], empty=int(not calls))
        self.assertEqual((total["blocks"],total["new"],total["reused"]), (12,6,34))
        self.assertGreater(total["empty"], 0)

    def test_two_calls_and_truncation(self):
        def change(calls):
            call, = calls
            call.update(cached_prompt_tokens=3, completion_tokens=call["cap"], text="t"*call["cap"],
                        finish="length", completion_ids=[ord("t")]*call["cap"])
        for p in ("fixed","natural"):
            args, extra = double(p)
            ordinary = reread(args, extra)
            self.assertEqual((ordinary["new"],ordinary["cut"]), (2,0))
            changed = w._block(*args, engine=Live("reader", predict=lambda q:"NONE", mutate=change))
            bill = reread(args, changed)
            self.assertEqual((bill["new"],bill["cut"],bill["cached_prompt_tokens"]), (2,2,6))
            self.assertEqual(bill["completion_tokens"], 2*args[-1]["meta"]["caps"][1])
            self.assertEqual(bill["uncached_tokens"], bill["total_tokens"]-6)
            self.assertEqual(bill["upper"], ordinary["upper"])

    def test_broken_seals(self):
        args, extra = double("fixed")
        for name in ("base","extra_pin"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                recount(args, extra, **{name:"0"*64})
        for field in ("source","base"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                recount(args, dict(extra, **{field:"0"*64}))

    def test_freshly_hashed_corruption(self):
        args, good = double("natural")
        for fault in ("probe", "cut", "answer", "seed", "position", "role", "adapter", "finish", "cost",
                      "hash", "cache", "cap", "group", "swap", "drop", "extra", "stats", "roles", "calls",
                      "upper", "record", "status", "order", "board", "change", "base_key", "base_answer",
                      "tape", "supplement_key", "inactive", "missing_control", "cross_position"):
            x = deepcopy(good)
            arc, records = x["calls"], x["records"]
            groups = arc["groups"]
            call = groups[0][0]
            active = [r for r in records if r["controls"]]
            current = next(r["controls"]["H1"] for r in active if r["controls"]["H1"]["tape"]=="supplement")
            reuse = next(r["controls"]["H1"] for r in active if r["controls"]["H1"]["tape"]=="base")
            if fault == "probe": current["probe"]["request_id"] = "0"*64
            if fault == "cut": current["probe"]["cut"] = True
            if fault == "answer": current["probe"]["answer"] = "changed"
            if fault == "seed": call["seed"] += 1
            if fault == "position": call["position"] = 1
            if fault == "role": call["action"] = "wave:4:answerer"
            if fault == "adapter": call["adapter"] = True
            if fault == "finish": call["finish"] = "length"
            if fault == "cost": call["total_tokens"] += 1
            if fault == "hash": call["completion_ids"][0] += 1
            if fault == "cache": call["cached_prompt_tokens"] = call["prompt_tokens"]+1
            if fault == "cap": arc["caps"][1] *= 2
            if fault == "group": groups[0].append(deepcopy(call))
            if fault == "swap": groups.reverse()
            if fault == "drop": groups.pop()
            if fault == "extra": groups.append(deepcopy(groups[0]))
            if fault == "stats": arc["stats"]["submissions"] = [2]
            if fault == "roles": arc["stats"]["roles"]["answerer"]["calls"] += 1
            if fault == "calls": x["counts"]["new"] += 1
            if fault == "upper": x["upper"]["calls"] += 1
            if fault == "record": records.pop()
            if fault == "status": records[0]["status"] = "not_assigned"
            if fault == "order": records.reverse()
            if fault == "board": current["board"] = "0"*64
            if fault == "change": current["different"] = not current["different"]
            if fault == "base_key": reuse["key"] = "repeat"
            if fault == "base_answer": reuse["probe"]["answer"] = "changed"
            if fault == "tape": current["tape"] = "base"
            if fault == "supplement_key": current["key"] = "R1"
            if fault == "inactive": next(r for r in records if not r["controls"])["controls"] = active[0]["controls"]
            if fault == "missing_control": active[0]["controls"].pop("H1")
            if fault == "cross_position": reuse.update(tape="supplement",key="H1",probe=current["probe"])
            reseal(x)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                recount(args, x)


if __name__ == "__main__":
    unittest.main()
