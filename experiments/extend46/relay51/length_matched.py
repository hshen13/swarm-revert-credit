"""Matched-length development rendering. This module has no formal evaluation mode."""
from functools import lru_cache
from hashlib import sha256
import json,re
from pathlib import Path
from fixture import make as original,_layout,as_item
D=Path(__file__).resolve().parent
E=D.parent/"evidence"/"relay51"

@lru_cache(maxsize=1)
def data():
    d=json.loads((E/"bank.json").read_bytes())
    for name,h in d["sources"].items():
        assert sha256(((D if name.endswith(".py") else E)/name).read_bytes()).hexdigest()==h
    assert len(d["positions"])==384
    words=[_layout(f)[0][i] for f,i in d["positions"]]
    assert len(set(words))==384 and not set(words)&{n for f in range(12) for n in _layout(f)[0]}
    return words

@lru_cache(maxsize=4)
def mapping(family):
    if type(family)!=int or family not in range(4):raise ValueError("development families 0..3 only")
    return dict(zip(_layout(family)[0],data()[family*96:(family+1)*96],strict=True))

def make(kind,family,i,p,q,reverse=False,distractor=1,*,swap_surface=False,swap_recency=False):
    view,key=original(kind,family,i,p,q,reverse,distractor,
                      swap_surface=swap_surface,swap_recency=swap_recency)
    lookup=mapping(family)
    def swap(text):
        return re.sub(r"\b[A-Z][a-z]{5}\b",lambda m:lookup.get(m[0],m[0]),text)
    new_view=dict(question=swap(view["question"]), evidence=[swap(doc) for doc in view["evidence"]])
    # Label rendering is separate. The policy view is a pure text-to-text mapping.
    def transform(x):
        if isinstance(x,str):return swap(x)
        if isinstance(x,list):return [transform(a) for a in x]
        return x
    return new_view,{k:transform(v) for k,v in key.items()}

def audit():
    from unittest.mock import patch
    from itertools import permutations,product
    import test_fixture as t
    import blindcheck as b
    api=t.frozen(t.ROOT)
    with patch.object(b,"make",make):
        report=b.audit(list(range(4)))
    assert report["passed"] and report["renderings"]==13824
    tested=0
    with patch.object(t,"make",make):
        for kind in t.KINDS:
            for i,p,q in product(range(3),permutations(range(3)),permutations(range(3))):
                for shift in ((1,2) if kind=="misleading" else (1,)):
                    f=tested%4
                    for reverse in (False,True):
                        t.example(api,(kind,f,i,p,q,shift),reverse,flip=bool(f%2),clock=kind in t.EQUAL and bool(f//2))
                    tested+=1
    assert tested==648
    print("verified both orders on",tested,"scripted worlds and",report["renderings"],"balanced text renderings")
if __name__=="__main__":audit()
