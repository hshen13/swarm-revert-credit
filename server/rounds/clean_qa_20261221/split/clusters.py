"""Create diagnostic clusters for paired question resampling, independent of model output.

python -B split/clusters.py /workspace/arr_swarm plan/clean results/clusters.json
IDs follow split.json held order. Each cluster joins all questions connected by
one or more shared normalized supporting paragraph bodies, including transitive links.
Use the entire connected component as a resampling unit. For each bootstrap draw
sample the number of components with replacement, then divide summed question-level
paired differences by the number of questions in that draw.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import argparse
import json
import re
import string

def groups(support_sets):
    parent=list(range(len(support_sets)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    first={}
    for i,docs in enumerate(support_sets):
        if not docs:
            raise ValueError("Every question needs a nonempty supporting paragraph")
        for text in sorted(docs):
            p=root(i)
            q=root(first.setdefault(text,i))
            parent[max(p,q)]=min(p,q)
    order={}
    return [order.setdefault(root(i),len(order)) for i in range(len(parent))]

def normalize(text):
    raw=text.lower().translate(str.maketrans("","",string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",raw).split())

def make(source,folder):
    raw=(folder/"split.json").read_bytes()
    if sha256(raw).hexdigest()!="e63c866040c85c52d019c044569b7585000d7fb25161374c9715bcac3e7a5ab6":
        raise ValueError("Unexpected cohort")
    ids=json.loads(raw)["held"]
    selected=set(ids)
    support={}
    h=sha256()
    with (source/"data/raw/musique_dev.jsonl").open("rb") as f:
        for line in f:
            h.update(line)
            q=json.loads(line)
            k="musique:"+q["id"]
            if k in selected and q["answerable"]:
                if k in support:
                    raise ValueError("Duplicate source item")
                support[k]={normalize(p["paragraph_text"]) for p in q["paragraphs"]
                            if p["is_supporting"]}-{""}
    if h.hexdigest()!="15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b":
        raise ValueError("Unexpected source")
    labels=groups([support[k] for k in ids])
    counts=Counter(labels)
    if (len(ids),len(support),len(counts),max(counts.values()),sum(n==1 for n in counts.values()))!=(300,300,164,14,121):
        raise ValueError("Unexpected cluster statistics")
    return {"ids":ids,"clusters":labels}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("folder",type=Path)
    parser.add_argument("output")
    args=parser.parse_args()
    result=make(args.source,args.folder)
    data=(json.dumps(result,sort_keys=True,separators=(",",":"))+"\n").encode()
    if args.output!="-":
        output=Path(args.output)
        if output.exists() or output.is_symlink():
            if output.is_symlink() or output.read_bytes()!=data:
                raise ValueError("Refusing to overwrite changed clusters")
        else:
            output.parent.mkdir(exist_ok=True,parents=True)
            with output.open("xb") as f:
                f.write(data)
            if output.read_bytes()!=data:
                raise ValueError("Cluster export mismatch")
    print("164 support components, 121 singletons, largest 14, SHA256",sha256(data).hexdigest())
