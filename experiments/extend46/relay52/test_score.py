"""Ephemeral scripted A13-shaped events. No generator, model, saved samples or answer files."""
from copy import deepcopy
from hashlib import sha256
import json
import unittest

if __package__:
    from .score import score
else:
    from score import score

BRANCH = ("factual","rerun","sham","drop_primary","drop_backup","drop_both","drop_first_accepted")


def sha(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def assigned(kind,n,reverse=False):
    tokens = [sha([n,s])[:12] for s in range(10)]
    x,y,z = tokens[:3],tokens[3:6],tokens[6:9]
    backup = dict(exclusive=None,unrelated=tokens[-1],misleading=x[1]).get(kind,x[0])
    return dict(id=sha(("opaque",n))[:20],kind=kind,primary=int(reverse),backup=int(not reverse),
                mediator=3,terminal=4,x=x,y=y,z=z,p=[0,1,2],q=[0,1,2],i=0,
                entry=x[0],mid=y[0],answer=z[0],off_route=tokens[-1],backup_entry=backup)


def script(k,which,factual=None,behavior="default"):
    """A deterministic test double. Each generated request forms a size-one batch."""
    p,b,m,t = (k[x] for x in ("primary","backup","mediator","terminal"))
    fresh = which in ("factual","rerun")
    first = [] if not factual else [w["reader"] for w in factual["waves"][0]["readers"]
                                     if w["reader"] in (p,b) and w["posted"]]
    dropped = {"drop_primary":[p],"drop_backup":[b],"drop_both":sorted([p,b]),
               "drop_first_accepted":first[:1]}.get(which,[])
    board,waves,calls = [],[],[]
    def issue(action,text):
        c = dict(action=action,text=text,seed=7,cap=16,finish="stop")
        sig = sha((action,k["id"],board if not action.startswith("wave:1:") else []))
        calls.append(dict(action=action,seed=7,cap=16,adapter=True,request_sha256=sig,
                          batch=len(calls),position=0,batch_size=1,batch_sha256=sha([sig]),response=dict(c)))
        return c
    def wave(writes,answer=None,final=False):
        number = len(waves)+1
        before = list(board)
        reply = None if answer is None else issue(f"wave:{number}:answerer",answer)
        readers = []
        for slot,value,triggers in writes:
            action = f"wave:{number}:reader:{slot}"
            text = "NONE" if value is None else "BAD" if value is False else "VALUE: "+value
            if number==1 and slot in dropped:
                c = dict(action=action,text="NONE",suppressed=True)
                value = None
            elif number==1 and not fresh:
                c = deepcopy(factual["waves"][0]["readers"][slot]["call"])
            else:
                c = issue(action,text)
            status,card = ("none" if value is None else "format"),None
            if value:
                title = "slot"+str(0 if slot in (p,b) and k["kind"]=="same_title" else slot)
                phrase = value
                if behavior=="citation" and number==1 and slot==p:
                    phrase += " "+k["answer"]
                card = dict(reader=slot,value=value,key=title,sentence=phrase)
                status = "duplicate_pair" if any(x["key"]==title and x["value"]==value for x in board) else "posted"
                if status=="posted":
                    board.append(dict(card,wave=number,share=slot))
            readers.append(dict(reader=slot,share=slot,used=True,posted=status=="posted",triggers=triggers,
                                check=status,call=c,card=card))
        waves.append(dict(wave=number,readers=readers,answerer=reply,final_answerer=final,
                          board_before=before,board=list(board)))
    initial = {p:k["entry"],b:k["backup_entry"]}
    if behavior=="early":
        initial[t] = k["answer"]
    if behavior=="none":
        initial = {}
    wave([(s,initial.get(s),[]) for s in range(16)])
    incoming = list(dict.fromkeys(c["value"] for c in board if c["value"] in k["x"]))
    result = None
    if incoming and behavior!="early":
        slot = 0 if k["entry"] in incoming else 1
        mid = k["y"][slot]
        wave([(m,False if behavior=="bad" else mid,incoming)])
        if behavior not in ("bad","stop"):
            wave([(t,k["z"][slot],[mid])],"MORE")
            result = k["z"][slot]
    elif behavior=="early":
        result = k["answer"]
    if which=="rerun" and behavior=="rerun_change":
        result = k["z"][2]
    wave([],"ANSWER: "+result if result else "INVALID",behavior!="stop" or len(waves)!=2)
    row = dict(problem=k["id"],episode="I8:A1:16:"+k["id"]+":0",share_count=16,width=16,replicate=0,
               waves=waves,answer=result,parsable=result is not None,em=None,f1=None)
    source = row if fresh else factual
    audit = []
    for s,w in enumerate(waves[0]["readers"]):
        previous = source["waves"][0]["readers"][s]
        original = previous["call"]
        audit.append(dict(reader=s,action=original["action"],
                          state="sampled" if fresh else "suppressed" if s in dropped else "fixed",
                          request_sha256=sha((original["action"],k["id"],[])),source_call_sha256=sha(original),
                          posted=w["posted"],check=w["check"],source_posted=previous["posted"],
                          source_check=previous["check"]))
    row["audit52"] = dict(branch=which,pair=[p,b],suppressed=dropped,first_wave=audit,calls=calls)
    return row


def cases(config):
    keys = [assigned(k,i,r) for i,(k,r,_) in enumerate(config)]
    rows = {name:[] for name in BRANCH}
    for i,(k,(_,_,behavior)) in enumerate(zip(keys,config,strict=True)):
        for name in BRANCH:
            rows[name].append(script(k,name,None if name=="factual" else rows["factual"][i],behavior))
    return rows,keys


class TestScore(unittest.TestCase):
    def test_assignments(self):
        kinds = ("exclusive","same_title","distinct_titles","misleading","unrelated")
        rows,keys = cases([(k,r,"default") for k in kinds for r in [False,True]])
        before = sha((rows,keys))
        result = score(rows,keys)
        self.assertEqual(before,sha((rows,keys)))
        text = json.dumps(result,allow_nan=False)
        for k in keys:
            self.assertNotIn(k["id"],text)
            self.assertNotIn(k["answer"],text)
        self.assertEqual(result["n"],10)
        for k in kinds:
            group = result["groups"][k]
            self.assertEqual(group["n"],2)
            self.assertEqual(set(group["branches"]),set(BRANCH))
            counts = {a:x["counts"] for a,x in group["branches"].items()}
            self.assertEqual(counts["factual"]["linked_all_and_em"],2)
            self.assertEqual(counts["sham"]["em"],2)
            self.assertEqual(counts["drop_both"]["linked_all"],0)
            self.assertEqual(counts["drop_both"]["em"],0)
            n = 2 if k in ("same_title","distinct_titles") else 0
            self.assertEqual(counts["drop_primary"]["em"],n)
            self.assertEqual(counts["drop_backup"]["em"],2)
            self.assertEqual(group["paired"]["drop_primary_minus_drop_both"]["delta"]["em"],n/2)
            if k=="same_title":
                self.assertEqual(counts["factual"]["backup_rejected"],1)
                self.assertEqual(counts["factual"]["primary_rejected"],1)
                self.assertEqual(counts["drop_first_accepted"]["linked_all"],2)
            if k=="misleading":
                self.assertEqual(counts["drop_first_accepted"]["em"],1)
                self.assertEqual(counts["drop_primary"]["mediator_other"],2)

    def test_denominators(self):
        modes = ("early","citation","bad","stop","none","rerun_change")
        rows,keys = cases([("exclusive",False,m) for m in modes])
        group = score(rows,keys)["groups"]["exclusive"]
        c = group["branches"]["factual"]["counts"]
        self.assertEqual(c["em"],3)
        self.assertEqual(c["em_without_link"],1)
        self.assertEqual(c["linked_all"],2)
        self.assertEqual(c["linked_all_no_early_exposure"],1)
        self.assertEqual(c["early_answer_value"],1)
        self.assertEqual(c["early_answer_visible"],2)
        self.assertEqual(c["mediator_malformed"],1)
        self.assertEqual(c["unparsed"],3)
        self.assertEqual(c["terminal_uncalled"],4)
        self.assertEqual(c["early_stop"],4)
        self.assertEqual(c["wave3_declined_more"],1)
        self.assertEqual(c["wave3_no_frontier"],1)
        self.assertEqual(c["ended_before_wave3"],2)
        self.assertEqual(group["branches"]["drop_first_accepted"]["counts"]["mask_empty"],1)
        self.assertEqual(group["paired"]["factual_minus_rerun"]["delta"]["em"],1/6)
        self.assertEqual(group["paired"]["factual_minus_rerun"]["counts"]["any_matching_request_reply_changed"],1)
        self.assertEqual(group["paired"]["factual_minus_sham"]["delta"]["em"],0)

    def test_reject_tampering(self):
        orig = cases([("exclusive",False,"default"),("same_title",True,"default")])
        for variant in ("id","order","key","truth","nested","pair","position","group","missing",
                        "source_hash","mask","first","forced","board","drift","trigger","parsed"):
            with self.subTest(variant):
                r,k = deepcopy(orig)
                x = r["sham"][0]
                if variant=="id": k[1]["id"]=k[0]["id"]
                if variant=="order": r["rerun"].reverse()
                if variant=="key": k[0]["answer"]=k[0]["z"][1]
                if variant=="truth": x["em"]=0
                if variant=="nested": x["waves"][0]["readers"][0]["gold"]="dummy"
                if variant=="pair": x["audit52"]["pair"].reverse()
                if variant=="position": x["audit52"]["calls"][0]["position"]+=1
                if variant=="group": k[0]["kind"]="misleading"
                if variant=="missing": del r["drop_both"]
                if variant=="source_hash": x["audit52"]["first_wave"][0]["source_call_sha256"]="0"*64
                if variant=="mask": r["drop_backup"][0]["audit52"]["suppressed"]=[]
                if variant=="first": r["drop_first_accepted"][1]["audit52"]["suppressed"]=[1]
                if variant=="forced": r["drop_both"][0]["waves"][0]["readers"][0]["call"]["seed"]=12
                if variant=="board": x["waves"][1]["board_before"]=[]
                if variant=="drift": x["waves"][0]["readers"][0]["call"]["seed"]+=1
                if variant=="trigger": x["waves"][1]["readers"][0]["triggers"]=["bad"]
                if variant=="parsed": x["answer"]=None
                with self.assertRaises(ValueError):
                    score(r,k)


if __name__=="__main__":
    unittest.main()
