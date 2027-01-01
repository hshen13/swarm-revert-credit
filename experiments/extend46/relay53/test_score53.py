"""CPU-only checks using in-memory synthetic records. No models or datasets."""
from copy import deepcopy
from pathlib import Path
import json
import sys
import unittest

if __package__:
    from .score53 import score,old,FIXED,NATURAL
else:
    from score53 import score,old,FIXED,NATURAL

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
try:
    from relay52.test_score import cases,sha
finally:
    sys.path.pop(0)


def records(extra=False):
    configs = [(k,r,"default") for k in old.KINDS for r in (True,False)]
    if extra:
        configs += [("exclusive",False,m) for m in ("none","bad","rerun_change","citation")]
    return cases(configs)


def fixed_fixture(natural):
    """Construct fixed events in a private copy of the synthetic test data."""
    rows = deepcopy(natural)
    for subrows in rows.values():
        final_calls = []
        for i,row in enumerate(subrows):
            row["protocol"] = FIXED
            waves = row["waves"]
            last = waves.pop()
            calls = row["audit52"]["calls"]
            final = calls.pop()
            if len(waves)==3:
                waves[-1]["answerer"] = None
                calls[:] = [c for c in calls if c["action"]!="wave:3:answerer"]
            while len(waves)<3:
                board = waves[-1]["board"]
                waves.append(dict(wave=len(waves)+1,readers=[],board_before=board,board=board,
                                  answerer=None,final_answerer=False,start=None,engine_end=None,task_end=None))
            last.update(wave=4,final_answerer=True)
            name = "wave:4:answerer"
            last["answerer"]["action"] = name
            waves.append(last)
            final.update(action=name,batch=80,position=i,batch_size=len(subrows),
                         request_sha256=sha([row["problem"],name,last["board"]]))
            final["response"]["action"] = name
            calls.append(final)
            final_calls.append(final)
        commitment = sha([x["request_sha256"] for x in final_calls])
        for call in final_calls:
            call["batch_sha256"] = commitment
    return rows


class ScheduleTest(unittest.TestCase):
    def test_natural_unchanged(self):
        natural,keys = records(True)
        before = sha((natural,keys))
        checked = score(natural,keys,protocol=NATURAL)
        self.assertEqual(checked.pop("protocol"),NATURAL)
        self.assertEqual(checked,old.score(natural,keys))
        self.assertEqual(before,sha((natural,keys)))
        with self.assertRaises(TypeError):
            score(natural,keys)
        for bad in (None,FIXED,"", "auto"):
            with self.assertRaises(ValueError):
                score(natural,keys,protocol=bad)

    def test_fixed_endpoints(self):
        natural,keys = records(True)
        rows = fixed_fixture(natural)
        before = sha((rows,keys))
        result = score(rows,keys,protocol=FIXED)
        self.assertEqual(sha((rows,keys)),before)
        self.assertEqual(result["protocol"],FIXED)
        old_result = old.score(natural,keys)
        for group,stats in result["groups"].items():
            for branch,item in stats["branches"].items():
                current = item["counts"]
                earlier = old_result["groups"][group]["branches"][branch]["counts"]
                for name in ("linked_all","linked_mid_terminal","em","mediator_uncalled","terminal_uncalled",
                             "unparsed","early_answer_visible","primary_rejected","terminal_correct"):
                    self.assertEqual(current[name],earlier[name])
                for name in ("early_stop","wave3_more","wave3_declined_more","ended_before_wave3"):
                    self.assertEqual(current[name],0)
                self.assertEqual(current["fixed_answerer_called"],item["n"])
                self.assertEqual(current["third_wave_has_readers"]+current["wave3_no_frontier"],item["n"])
            for contrast,c in stats["paired"].items():
                self.assertEqual(c["counts"]["different_stop_wave"],0)
                self.assertEqual(c["delta"]["em"],old_result["groups"][group]["paired"][contrast]["delta"]["em"])
        overall = result["groups"]["all"]
        self.assertEqual(overall["branches"]["drop_both"]["counts"]["wave2_no_frontier"],len(keys))
        self.assertEqual(overall["branches"]["drop_both"]["actual_calls"],len(keys))
        self.assertEqual(overall["branches"]["factual"]["counts"]["wave3_no_frontier"],2)
        self.assertEqual(overall["paired"]["factual_minus_rerun"]["counts"]["em_left_only"],1)
        payload = json.dumps(result,allow_nan=False)
        self.assertTrue(all(k["id"] not in payload and k["answer"] not in payload for k in keys))

    def test_fixed_rejects_changes(self):
        natural,keys = cases([("exclusive",False,"default"),("same_title",True,"default")])
        good = fixed_fixture(natural)
        with self.assertRaises(ValueError):
            score(good,keys,protocol=NATURAL)
        for change in ("protocol","no_protocol","mixed","early_more","early_final","empty_clock","resumed",
                       "missing_stage","false_final","late_reader","extra_output","bad_mask","truth","timing",
                       "terminal_order","terminal_commitment","unexpected_trial_order","false_reply"):
            with self.subTest(change):
                rows = deepcopy(good)
                row = rows["sham"][0]
                waves = row["waves"]
                idle = rows["drop_both"][0]["waves"]
                calls = row["audit52"]["calls"]
                if change=="protocol": row["protocol"]=NATURAL
                if change=="no_protocol": del row["protocol"]
                if change=="mixed": rows["sham"]=natural["sham"]
                if change=="early_more": waves[2]["answerer"]=dict(text="MORE",action="wave:3:answerer")
                if change=="early_final": waves[1]["final_answerer"]=True
                if change=="empty_clock": idle[1]["start"]=0.
                if change=="resumed": idle[2]["readers"]=waves[2]["readers"]
                if change=="missing_stage": idle.pop(2)
                if change=="false_final": waves[3]["final_answerer"]=False
                if change=="late_reader": waves[3]["readers"]=waves[2]["readers"]
                if change=="extra_output": calls.append(deepcopy(calls[-1]))
                if change=="bad_mask": rows["drop_primary"][0]["audit52"]["suppressed"]=[]
                if change=="truth": row["waves"][1]["gold"]=True
                if change=="timing": calls[-1]["batch"]=0
                if change=="terminal_order": calls[-1]["position"]=1
                if change=="terminal_commitment": calls[-1]["batch_sha256"]="0"*64
                if change=="unexpected_trial_order": rows["rerun"].reverse()
                if change=="false_reply": waves[3]["answerer"]["text"]="NONE"
                with self.assertRaises(ValueError):
                    score(rows,keys,protocol=FIXED)


if __name__=="__main__":
    unittest.main()
