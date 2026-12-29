"""Independent CPU audit for the frozen QA experiment. Never loads model outputs.

python -B split/sensitivity.py /workspace/arr_swarm plan/clean results/masks.json
Pass '-' for a read-only dry run that prints just hashes, counts and diagnostics.
True always means kept. Array order is split.json's original held ID order.
"""
from collections import defaultdict, Counter
from functools import lru_cache
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import re
import string

EXPECTED = {
    "split.json": "e63c866040c85c52d019c044569b7585000d7fb25161374c9715bcac3e7a5ab6",
    "split_audit.json": "7de2d9998d8f8fbd2f0c8c04b6161e7063e5c8b65432fdaf94c6273cfd1f1b8e",
    "musique_train.jsonl": "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a",
    "musique_dev.jsonl": "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
}

def check(value, reason):
    if not value:
        raise ValueError(reason)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def ordered_sha(keys):
    return sha("\n".join(keys).encode("utf8"))

def read_pinned(path):
    b = path.read_bytes()
    check(sha(b)==EXPECTED[path.name], "unexpected content for "+path.name)
    return json.loads(b)

def source(path):
    h=hashlib.sha256()
    rows={}
    with path.open("rb") as f:
        for line in f:
            h.update(line)
            obj=json.loads(line)
            if obj["answerable"]:
                key="musique:"+obj["id"]
                check(key not in rows,"duplicate source ID")
                rows[key]=obj
    check(h.hexdigest()==EXPECTED[path.name], "unexpected raw source")
    keys=sorted(rows)
    Random(20261126).shuffle(keys)
    return rows,keys

def old_300(raw_dev, omitted):
    rng=Random(20261207)
    selected=[]
    for hops,count in ((2,156),(3,94),(4,50)):
        eligible=sorted(k for k,v in raw_dev.items() if k not in omitted
                        and len(v["question_decomposition"])==hops)
        selected.extend(rng.sample(eligible,count))
    rng.shuffle(selected)
    return selected

def compare_exports(raw, ids, file_input, file_label):
    visible=list(map(json.loads,file_input.splitlines()))
    labels=list(map(json.loads,file_label.splitlines()))
    check(len(visible)==len(labels)==len(ids), "mismatched records")
    for k,view,y in zip(ids,visible,labels):
        r=raw[k]
        full=[p["title"]+"\n"+p["paragraph_text"] for p in r["paragraphs"]]
        check(view==dict(id=k,question=r["question"],evidence=full),
              "policy export must contain exactly the ID, question and unannotated passages")
        aliases=list(dict.fromkeys([r["answer"],*r["answer_aliases"]]))
        final=r["question_decomposition"][-1]
        expected=aliases if final["answer"]==r["answer"] else [final["answer"]]
        check(y==dict(id=k,answers=aliases,last_hop_aliases=expected,
                      last_hop_paragraph=final["paragraph_support_idx"]), "label export differs")
        check(0<=final["paragraph_support_idx"]<len(full)
              and r["paragraphs"][final["paragraph_support_idx"]]["is_supporting"],
              "last hop has no supporting paragraph")

_PUNCT=str.maketrans({s:None for s in string.punctuation})
@lru_cache(maxsize=150000)
def normal(raw):
    filtered=raw.lower().translate(_PUNCT)
    return " ".join(re.sub(r"\b(?:the|an|a)\b"," ",filtered).split())

def features(text,k=1):
    words=text.split()
    if k==1:
        return frozenset(words)
    if len(words)<k:
        return frozenset([tuple(words)]) if words else frozenset()
    return frozenset(zip(*(words[j:] for j in range(k))))

class WordIndex:
    """Exact set intersections by term postings, independent of builder's prefix filter."""
    def __init__(self, docs, k=1):
        self.k=k
        self.length=[]
        self.postings=defaultdict(list)
        for doc in set(docs):
            tokens=features(doc,k)
            for token in tokens:
                self.postings[token].append(len(self.length))
            self.length.append(len(tokens))
        self.cache={}

    def peak(self,text):
        """Return maximum Jaccard as floor percent. Comparisons at integer cutoffs are exact."""
        if text not in self.cache:
            tokens=features(text,self.k)
            overlaps=Counter()
            for t in tokens:
                overlaps.update(self.postings.get(t,()))
            self.cache[text]=max((100*c//(len(tokens)+self.length[j]-c)
                                  for j,c in overlaps.items()),default=0)
        return self.cache[text]

class Item:
    def __init__(self, row):
        self.question=normal(row["question"])
        self.body={normal(p["paragraph_text"]) for p in row["paragraphs"]}-{""}
        self.support={normal(p["paragraph_text"]) for p in row["paragraphs"]
                      if p["is_supporting"]}-{""}
        self.components={h["id"] for h in row["question_decomposition"]}

def combine(rows, ids, attr):
    return set().union(*(getattr(rows[k],attr) for k in ids))

def pair(rows, left, right):
    body=combine(rows,left,"body")
    component=combine(rows,left,"components")
    qs={rows[k].question for k in left}
    qindex, pindex=WordIndex(qs),WordIndex(body)
    question_max=[qindex.peak(rows[k].question) for k in right]
    body_max=[max((pindex.peak(t) for t in rows[k].body),default=0) for k in right]
    counts={
        "ids":len(set(left)&set(right)),
        "component_ids":sum(bool(rows[k].components & component) for k in right),
        "exact_bodies":sum(bool(rows[k].body & body) for k in right),
        "exact_questions":sum(rows[k].question in qs for k in right),
        "bodies_jaccard85":sum(x>=85 for x in body_max),
        "bodies_jaccard90":sum(x>=90 for x in body_max),
        "questions_jaccard85":sum(x>=85 for x in question_max)}
    return counts,question_max,body_max

def no_shared(rows, mask, name, older, held):
    bodies=combine(rows,older,"body")
    supports=combine(rows,older,"support")
    hops=combine(rows,older,"components")
    mask[f"no_{name}_body"]=[rows[k].body.isdisjoint(bodies) for k in held]
    mask[f"no_{name}_support"]=[rows[k].support.isdisjoint(supports) for k in held]
    mask[f"no_{name}_support_in_any"]=[rows[k].support.isdisjoint(bodies) for k in held]
    mask[f"no_{name}_component"]=[rows[k].components.isdisjoint(hops) for k in held]

def audit(root,folder):
    split=read_pinned(folder/"split.json")
    stats=read_pinned(folder/"split_audit.json")
    train,dev,held=[split[k] for k in ("train","dev","held")]
    check([len(train),len(dev),len(held)]==[128,50,300] and len(set(train+dev+held))==478,
          "question partitions not disjoint")
    train_rows,training=source(root/"data/raw/musique_train.jsonl")
    dev_rows,development=source(root/"data/raw/musique_dev.jsonl")
    previous=development[50:100]
    m300=old_300(dev_rows,set(previous+train))
    check(train==training[:128] and
          stats["historic_checksums"]==dict(train=ordered_sha(train),dev=ordered_sha(previous),
                                            m300=ordered_sha(m300)), "historical order failed")
    replacements=set(dev)-set(previous)
    check(len(replacements)==6 and replacements<=set(training[2000:]), "unexpected dev replacements")
    old_dev=set(development[:700]+m300)
    excluded=set(training[:2000]) | old_dev
    check(not excluded.intersection(held) and len(excluded)==stats["excluded_ids"]==2915 and
          len(old_dev)==stats["excluded_dev_ids"]==915, "legacy item reused")
    allrows={**train_rows,**dev_rows}
    check(len(allrows)==len(train_rows)+len(dev_rows), "overlap in upstream IDs")
    for name,keys in split.items():
        check(ordered_sha(keys)==stats["ids_sha256"][name],"ID order drift")
        inferred=Counter(str(len(allrows[k]["question_decomposition"])) for k in keys)
        check(dict(inferred)==stats["hop_counts"][name],"hop strata differ")
        i,j=f"{name}.inputs.jsonl",f"{name}.labels.jsonl"
        x,y=(folder/i).read_bytes(),(folder/j).read_bytes()
        check(sha(x)==stats["files_sha256"][i] and sha(y)==stats["files_sha256"][j],
              "frozen exports changed")
        compare_exports(allrows,keys,x,y)
    legacy_q=WordIndex(normal(allrows[k]["question"]) for k in excluded)
    historical=[legacy_q.peak(normal(allrows[k]["question"])) for k in held]
    check(max(historical)<85, "historical near-duplicate question")
    rows={k:Item(allrows[k]) for k in set(train+dev+held)|old_dev}
    td,_,_=pair(rows,train,dev)
    th,tq,tp=pair(rows,train,held)
    dh,dq,dp=pair(rows,dev,held)
    checks={"train_to_dev":td,"train_to_held":th,"dev_to_held":dh}
    check(checks==stats["checks"], "independent duplicate screen differs")
    for group in checks.values():
        check(not any(v for k,v in group.items() if k!="bodies_jaccard85"),
              "a prohibited cross-split overlap survived")
    mask={"all":[True]*len(held)}
    for name,keys in [("old300",m300),("old_dev50",previous),("old_dev200",development[:200]),
                      ("old_test500",development[200:700]),("legacy_dev",old_dev)]:
        no_shared(rows,mask,name,keys,held)
    for name,old in [("old300","old_300"),("old_dev50","old_50"),("legacy_dev","all_legacy_dev_pools")]:
        counts=stats["legacy_overlap"][old]
        for kind,countname in (("body","any_body"),("support","shared_support_body"),
                               ("component","shared_component")):
            check(len(held)-sum(mask[f"no_{name}_{kind}"])==counts[countname],
                  f"legacy overlap mismatch for {name}/{kind}")
    mask["no_train_dev_body85"]=[max(a,b)<85 for a,b in zip(tp,dp)]
    mask["no_train_dev_body80"]=[max(a,b)<80 for a,b in zip(tp,dp)]
    mask["no_train_dev_question80"]=[max(a,b)<80 for a,b in zip(tq,dq)]
    mask["no_legacy_question80"]=[x<80 for x in historical]
    shingles=WordIndex(combine(rows,train+dev,"body"),5)
    mask["no_train_dev_shingles80"]=[all(shingles.peak(s)<80 for s in rows[k].body) for k in held]
    mask["strict_train_dev"]=[all(mask[c][i] for c in (
        "no_train_dev_body80","no_train_dev_question80","no_train_dev_shingles80","no_legacy_question80"))
        for i in range(len(held))]
    mask["strict_train_dev_no_old300_body"]=[a and b for a,b in
                                           zip(mask["strict_train_dev"],mask["no_old300_body"])]
    mask["strict_train_dev_no_old300_support"]=[a and b for a,b in
                                              zip(mask["strict_train_dev"],mask["no_old300_support"])]
    mask["strict_train_dev_no_old300_or_dev200_support"]=[a and b for a,b in
                                   zip(mask["strict_train_dev_no_old300_support"],mask["no_old_dev200_support"])]
    check(all(len(v)==len(held) and all(type(x) is bool for x in v) for v in mask.values()),
          "nonboolean or unaligned masks")
    return {"ids":held,"masks":mask,"counts":{k:sum(v) for k,v in mask.items()},"checks":checks,
            "split_sha256":EXPECTED["split.json"],"split_audit_sha256":EXPECTED["split_audit.json"],
            "held_order_sha256":ordered_sha(held)}

def save(path,result):
    b=(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n").encode("utf8")
    if path.exists() or path.is_symlink():
        check(not path.is_symlink() and path.read_bytes()==b, "refusing to replace existing mask data")
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("xb") as f:
            f.write(b)
        check(path.read_bytes()==b,"mask write mismatch")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("split_dir",type=Path)
    parser.add_argument("output")
    args=parser.parse_args()
    result=audit(args.source,args.split_dir)
    if args.output!="-":
        save(Path(args.output),result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("ids","masks")},sort_keys=True,indent=2))
