"""One balanced, explicitly development-only relay fixture. No formal test export."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"relay51"))
import blindcheck as b
from length_matched import make

def save(path,value):
    data=(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode()
    with path.open("xb") as stream:
        stream.write(data)
    return sha256(data).hexdigest()

def development():
    # Each lookup independently ranges over all three cyclic offsets.
    # Smaller subset for software tests. Do not reuse the codebook as unseen data.
    tables=[tuple((a+x)%3 for x in range(3)) for a in range(3)]
    both=(False,True)
    cases=[]
    checks={}
    for kind in b.KINDS:
        equal=kind in ("same_title","distinct_titles")
        wrong=kind=="misleading"
        bounds=b.Bounds()
        for i,p,q,surface,recency,reverse,offset in product(range(3),tables,tables,both,
                both if equal else (False,),both,(1,2) if wrong else (1,)):
            view,key=make(kind,0,i,p,q,reverse,offset,swap_surface=surface,swap_recency=recency)
            (a,c,m,t),_,titles,_,_=b.inspect_documents(kind,i,p,q,offset,view,key)
            answer=key["answer"]
            b.verify(b.read_public(view)==(answer,key["mid"],1 if kind=="exclusive" else 2),"unrecoverable")
            def visible(*hide,mask=False):
                return (view["question"],tuple(None if n in hide else b.redact(d) if mask and n in (a,c) else d
                            for n,d in enumerate(view["evidence"])))
            for name,index in [("no_sources",(a,c)),("no_mediator",(m,)),("no_terminal",(t,))]:
                bounds.add(name,visible(*index),answer,b.THIRD)
            bounds.add("all",visible(),answer,b.ONE)
            bounds.add("titles",titles,answer,b.THIRD)
            bounds.add("no_primary",visible(a),answer,b.ONE if equal else b.HALF if wrong else b.THIRD)
            bounds.add("no_backup",visible(c),answer,b.ONE)
            bounds.add("dates_hidden",visible(mask=True),answer,b.HALF if wrong else b.ONE)
            if equal:
                bounds.add("identity",visible(),a<c,b.HALF)
            cases.append((kind,view,key))
        summary=bounds.summary()
        b.verify(all(not x["different_classes"] and x["n"]==(216 if equal or wrong else 108)
                     for x in summary.values()),"unbalanced partial view")
        checks[kind]=summary
    b.verify(len(cases)==864,"development coverage")
    random.Random("relay52/cpu-development/assignment").shuffle(cases)
    ids=random.Random("relay52/cpu-development/id")
    views,routing,keys=[],[],[]
    for kind,view,key in cases:
        label=f"{ids.getrandbits(128):032x}"
        views.append(dict(id=label,**view))
        routing.append(dict(id=label,pair=[key["primary"],key["backup"]]))
        keys.append(dict(id=label,kind=kind,**key))
    b.verify(len(set(x["id"] for x in views))==864,"repeated ID")
    return views,routing,keys,checks

def prepare(public,private):
    if not __debug__:
        raise RuntimeError("normal Python required")
    public,private=public.resolve(),private.resolve()
    b.verify(not public.is_relative_to(private) and not private.is_relative_to(public),"separate directories")
    public.mkdir()
    private.mkdir()
    views,routing,keys,checks=development()
    manifest=dict(scope="development-only",n=len(views),
        views=save(public/"views.json",views),routing=save(public/"routing.json",routing))
    commitment=dict(input_sha256=save(public/"input.json",manifest),
                    keys_sha256=save(private/"keys.json",keys))
    save(private/"commitment.json",commitment)
    return dict(commitment=commitment,manifest=manifest,partial_views=checks)
