"""Optional raw-data verification, standard library only for MuSiQue.

Use label_blind_indices for future runs. The historical allocator is provided
solely to determine when the archived experiment departed from that first deal.
"""
import argparse
import hashlib
import json
import random
import re
import string
from collections import Counter,defaultdict
from pathlib import Path

def normalize(s):
    cleaned=s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",cleaned).split())

def order(keys):
    items=sorted(keys)
    if len(items)!=len(set(items)):
        raise ValueError("Duplicated question id")
    random.Random(20261126).shuffle(items)
    return items

def _deals(key,n,width):
    if n<0 or width<1:
        raise ValueError("Invalid number of passages or readers")
    material=json.dumps((20261126,key,width,"evidence"),separators=(",",":"),ensure_ascii=False).encode()
    rng=random.Random(int.from_bytes(hashlib.blake2s(material,digest_size=8).digest(),"big")>>1)
    indices=list(range(n))
    while True:
        rng.shuffle(indices)
        yield tuple(tuple(indices[i::width]) for i in range(width))

def label_blind_indices(key,n,width=16):
    """One deal. Never consult gold answers, supporting indices or a previous rollout."""
    return next(_deals(key,n,width))

def blind_input(key,question,evidence,width=16):
    """Construct the empty initial observations without any reference fields."""
    evidence=tuple(evidence)
    return tuple((question,(),tuple(evidence[i] for i in hand))
                 for hand in label_blind_indices(key,len(evidence),width))

def historical_deal(key,n,support,width=16):
    """Historical MuSiQue comparison only. Return allocation and shuffle count."""
    support=set(support)
    if not support.issubset(range(n)):
        raise ValueError("Invalid support indices")
    for k,hands in enumerate(_deals(key,n,width),1):
        if width==1 or len(support)<2 or sum(not support.isdisjoint(h) for h in hands)>1:
            return hands,k

def musique(path):
    with open(path,encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            q=json.loads(line)
            if q["answerable"]:
                yield "musique:"+q["id"],q

def bodies(q):
    return {normalize(p["paragraph_text"]) for p in q["paragraphs"]}-{""}

def audit(train_path,dev_path):
    train=order(k for k,_ in musique(train_path))[:128]
    q=dict(musique(dev_path))
    devorder=order(q)
    dev=devorder[50:100]
    mix=Counter()
    byhop=defaultdict(list)
    for key,row in q.items():
        h=len(row["question_decomposition"])
        mix[h]+=1
        if key not in train and key not in dev:
            byhop[h].append(key)
    quotas={h:divmod(300*n,sum(mix.values())) for h,n in mix.items()}
    extras=sorted(mix,key=lambda h:(-quotas[h][1],h))[:300-sum(a for a,_ in quotas.values())]
    rng=random.Random(20261207)
    m300=[x for h in sorted(mix) for x in rng.sample(sorted(byhop[h]),quotas[h][0]+int(h in extras))]
    rng.shuffle(m300)
    ids=set(m300)
    assert len(ids)==300 and len(train)==128 and len(dev)==50 and not ids.intersection(dev+train)
    q.update((k,row) for k,row in musique(train_path) if k in train)
    def questions(keys):
        return {normalize(q[k]["question"]) for k in keys}
    assert not questions(train)&questions(dev)
    assert not questions(ids)&questions(train+dev)
    def shared(group):
        seen=set().union(*(bodies(q[k]) for k in group))
        return {k for k in ids if seen & bodies(q[k])}
    def changed(group):
        result=set()
        for k in group:
            pars=q[k]["paragraphs"]
            support=[i for i,p in enumerate(pars) if p["is_supporting"]]
            assignment,count=historical_deal(k,len(pars),support)
            if count>1:
                result.add(k)
        return result
    ht,hd,moved=shared(train),shared(dev),changed(ids)
    # Surviving pilot files matched exactly this intersection. Public data alone
    # identify pool membership and do not establish that a model saw a question.
    pilot=ids.intersection(devorder[:200])
    older=ids.intersection(devorder[200:700])
    masks=dict(all=ids,without_train_overlap=ids-ht,without_dev_overlap=ids-hd,
               without_train_dev_overlap=ids-ht-hd,without_deal_change=ids-moved,
               without_project_pool=ids-pilot-older,without_pilot=ids-pilot,
               without_pilot_and_changed_deal=ids-pilot-moved,
               without_pilot_deal_shared=ids-pilot-moved-ht-hd,
               without_any_flags=ids-ht-hd-moved-pilot-older)
    flags={k:[int(i in v) for i in sorted(ids)] for k,v in masks.items()}
    def digest(keys):
        return hashlib.sha256("\n".join(keys).encode()).hexdigest()
    stats={"mu_train":digest(train),"mu_dev":digest(dev),"m300":digest(m300),
           "m300_sorted":digest(sorted(ids)),"reshuffled":[len(changed(g)) for g in (train,dev,ids)],
           "kept":{k:sum(v) for k,v in flags.items()},
           "mask_digest":hashlib.sha256(json.dumps(flags,sort_keys=True).encode()).hexdigest()}
    return flags,stats

if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("train")
    args.add_argument("dev")
    files=args.parse_args()
    flags,stats=audit(files.train,files.dev)
    folder=Path(__file__).resolve().parent
    assert flags==json.loads((folder/"keep.json").read_bytes())
    assert stats==json.loads((folder/"split_checks.json").read_bytes())
    print(json.dumps(stats,indent=2))
