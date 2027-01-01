"""Compare abstract single-deletion predictions to actual card validation, triggers and edits.
There is no generator or answer prediction here. All responses are specified fixtures.
"""
from pathlib import Path
import sys,json,hashlib
from collections import Counter
from itertools import product
from enumerate_relay import KINDS, ORDERS, worlds
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"learning"))
from test46 import D, ORIGINAL, FULL, consume, modify, load_cpu, example

def pinned():
    sw=D.parents[4]/"acl_verified_20261224/private/runtime/code/swarm"
    tr=D.parents[4]/"clean_qa_20261221/train"
    originals={k:consume((tr if k in ("clean_train.py","verify_train.py") else sw)/k,h)
               for k,h in ORIGINAL.items()}
    mods=modify("musique",FULL,originals,(D.parents[2]/"ref/split_audit.json").read_bytes(),5)
    return load_cpu(originals,mods)

def execute():
    ns,v=pinned()
    x=["Birch","Cedar","Alder","Spruce"]
    y=["Beryl","Topaz","Opal"]
    z=["Osprey","Heron","Falcon"]
    result={}
    ref=json.loads((HERE/"relay_bound.json").read_bytes())
    for kind,ordering in product(KINDS,ORDERS):
        order=ORDERS[ordering]
        counts={a:Counter() for a in ("drop_primary","drop_backup","drop_first_accepted")}
        for h,(i,p,q,j) in enumerate(worlds(kind)):
            owners={"p":order.index("p"),"b":order.index("b")}
            docs={owners["p"]:"Ledger\nCurrent route is "+x[i]+".",
                  2:"Atlas\n"+"\n".join(f"{x[a]} leads to {y[b]}." for a,b in enumerate(p)),
                  3:"Guide\n"+"\n".join(f"{y[a]} leads to {z[b]}." for a,b in enumerate(q))}
            proposals={(1,owners["p"]):"VALUE: "+x[i],(2,2):"VALUE: "+y[p[i]],(3,3):"VALUE: "+z[q[p[i]]]}
            if j is not None:
                docs[owners["b"]]=("Ledger" if kind=="same_title" else "Archive")+"\nPrior route is "+x[j]+"."
                proposals[1,owners["b"]]="VALUE: "+x[j]
            # The independent routing fixture expects a terminal call. Its stub is always
            # the same unrelated value and never enters the measured mediator/terminal posts.
            row,item,(task,_)=example(v,"unit"+str(h),docs,proposals,"Fixture")
            board=row["waves"][-1]["board"]
            assert [(a["reader"],a["value"]) for a in board[-2:]]==[(2,y[p[i]]),(3,z[q[p[i]]])]
            links={(w["wave"],a["reader"]):a["triggers"] for w in row["waves"] for a in w["readers"]}
            slots={a["reader"]:n for n,a in enumerate(board) if a["wave"]==1}
            assert len(slots)==(1 if kind in ("same_title","exclusive") else 2)
            source=item.policy_input()
            numbered=[ns["sentences"](source,hand) for hand in source.policy_evidence_indices(16)]
            for action,slot in zip(counts,(owners["p"],owners["b"],board[0]["reader"]),strict=True):
                hard=rd=board
                if slot in slots:
                    root=slots[slot]
                    hard,_=v.edit(board,links,root,True)
                    rd,trace=v.replay46(row,task,root,True)
                    assert (rd,trace)==ns["reconstruct"](source,numbered,row,root,True)
                    gone,_=ns["cone"](board,{(w["wave"],a["reader"]):a for w in row["waves"] for a in w["readers"]},root)
                    assert hard==[a for n,a in enumerate(board) if n not in gone]
                def terminal(cards):
                    assert (board[-2] in cards)==(board[-1] in cards)
                    return board[-1] in cards
                counts[action].update(worlds=1,hard_keep=int(terminal(hard)),rd_keep=int(terminal(rd)),
                                      rd_rescue=int(terminal(rd) and not terminal(hard)),accepted_root=int(slot in slots))
        for action,c in counts.items():
            expected=ref["cells"][kind][ordering][action]["counts"]
            assert all(c[k]==expected[k] for k in ("worlds","hard_keep","rd_keep","rd_rescue")), (kind,ordering,action,dict(c))
        result[kind+"_"+ordering]=counts
    return result

if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks require enabled assertions")
    data=execute()
    totals=sum((x for c in data.values() for x in c.values()),Counter())
    paths=[Path(__file__),HERE/"relay_bound.json",D/"test46.py",D/"learning46.py",D/"audit46.py"]
    blob=(json.dumps(dict(scope="Preset responses, static retention only. No language model.",
          files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
          results=data,totals=totals),indent=2,sort_keys=True)+"\n").encode()
    out=HERE/"routing.json"
    if out.exists():assert out.read_bytes()==blob
    else:
        with out.open("xb") as f:f.write(blob)
    print(totals)
