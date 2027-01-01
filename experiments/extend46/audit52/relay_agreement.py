"""Static post retention vs new downstream scripted replies. Development only, no model."""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import sys,subprocess,zlib,json

D=Path(__file__).resolve().parent
E=D.parent
sys.path[:0]=[str(E/p) for p in ("relay52","relay51","audit50")]
from routing import pinned
from test_fixture import frozen,ROOT
from execute import bind
from test_end_to_end import grade,prepare,read_bytes
from score import KINDS

def compare(ns,ver,task,row,num):
    cards=row["waves"][-1]["board"]
    if num is None:
        return {name:cards for name in ("card","hard","R0","RD")}
    source=task.policy_input()
    hands=source.policy_evidence_indices(16)
    q=dict(id=task.id,question=source.question,evidence=list(source.evidence))
    assert list(map(list,ver.hands_for(q)))==list(map(list,hands))
    numbered=[ns["sentences"](source,hand) for hand in hands]
    proposals={(w["wave"],p["reader"]):p for w in row["waves"] for p in w["readers"]}
    links={k:p["triggers"] for k,p in proposals.items()}
    hard,_=ver.edit(cards,links,num,True)
    gone,_=ns["cone"](cards,proposals,num)
    assert hard==[c for i,c in enumerate(cards) if i not in gone]
    edits=dict(card=cards[:num]+cards[num+1:],hard=hard)
    for name,recursive in (("R0",False),("RD",True)):
        edited,trace=ver.replay46(row,q,num,recursive)
        assert (edited,trace)==ns["reconstruct"](source,numbered,row,num,recursive)
        edits[name]=edited
    return edits

def evaluate(public,private,out,schedule):
    ns,ver=pinned()
    a=frozen(ROOT)
    plan=json.loads((public/"input.json").read_bytes())
    views=read_bytes(public/"views.json",plan["views"])
    pairs=read_bytes(public/"routing.json",plan["routing"])
    keys=json.loads((private/"keys.json").read_bytes())
    agg=defaultdict(lambda:defaultdict(Counter))
    for batch in schedule["index"]:
        start=batch["start"]
        buf=zlib.decompress((out/f"{start:04}.z").read_bytes())
        assert sha256(buf).hexdigest()==batch["sha256"]
        rows=json.loads(buf)
        for i,r in enumerate(rows["factual"],start):
            obj=bind(a.TaskInput,views[i],pairs[i])
            k=keys[i]
            kind=k["kind"]
            assert r["problem"]==obj.id==k["id"] and r["answer"]==k["answer"]
            board=r["waves"][-1]["board"]
            assert (board[-1]["reader"],board[-1]["wave"],board[-1]["value"])==(k["terminal"],3,k["answer"])
            roots={c["reader"]:j for j,c in enumerate(board) if c["wave"]==1}
            for arm in ("drop_primary","drop_backup","drop_first_accepted"):
                edited=rows[arm][i-start]
                slot,=edited["audit52"]["suppressed"]
                num=roots.get(slot)
                boards=compare(ns,ver,obj,r,num)
                actual=edited["waves"][-1]["board"]
                assert [c for c in actual if c["wave"]==1]==[c for c in boards["RD"] if c["wave"]==1]
                retained={name:int(board[-1] in b) for name,b in boards.items()}
                assert retained["hard"]<=retained["RD"]
                observed=int(board[-1] in actual)
                assert observed==int(edited["answer"]==k["answer"])
                c=agg[kind][arm]
                c.update(n=1,root=int(num is not None),scripted=observed,
                         **retained,rd_saved=retained["RD"]-retained["hard"])
                for name,value in retained.items():
                    c[name+"_false_keep"]+=int(value and not observed)
                    c[name+"_false_loss"]+=int(not value and observed)
    assert set(agg)==set(KINDS)
    for kind,by_arm in agg.items():
        for arm,c in by_arm.items():
            n=c["n"]
            assert n==(216 if kind in ("same_title","distinct_titles","misleading") else 108)
            assert c["RD_false_loss"]==0
            assert c["RD_false_keep"]==((n if arm=="drop_primary" else 0 if arm=="drop_backup" else n//2)
                                          if kind=="misleading" else 0)
            assert c["rd_saved"]==((n if arm=="drop_first_accepted" else n//2) if kind=="same_title" else 0)
    return agg

def main():
    if not __debug__:raise RuntimeError("normal Python required")
    reference=E/"relay52/SMOKE.json"
    with TemporaryDirectory() as t:
        public,private,out=(Path(t)/x for x in ("public","private","results"))
        proof=prepare(public,private)["commitment"]
        seal=subprocess.check_output([sys.executable,"-B",str(E/"relay52/scripted.py"),str(public),str(out),
                                      proof["input_sha256"]],text=True,cwd=public).strip()
        ref=read_bytes(reference,"d772d29bcd2d0a7d4daaca5c925dccf1b829b5a565b75153e188c4da712f69da")
        assert seal==ref["seal"] and grade(out,seal,private,proof)==ref["counts"]
        agg=evaluate(public,private,out,read_bytes(out/"seal.json",seal))
    files=[Path(__file__),E/"audit50/routing.py",reference]+[E/"learning"/file for file in
                                      ("audit46.py","learning46.py","test46.py")]
    report=dict(scope="Scripted development. Presence of the original terminal post, not model returns or rewards.",
                seal=seal,files={p.name:sha256(p.read_bytes()).hexdigest() for p in files},by_kind=agg)
    data=(json.dumps(report,sort_keys=True,indent=2)+"\n").encode()
    path=D/"scripted_agreement.json"
    if path.exists():assert path.read_bytes()==data
    else:
        with path.open("xb") as f:f.write(data)
    print(sha256(data).hexdigest())
    for k,d in sorted(agg.items()):
        print(k,[(a,*(d[a][name] for name in ("n","root","hard","RD","scripted"))) for a in sorted(d)])
if __name__=="__main__":main()
