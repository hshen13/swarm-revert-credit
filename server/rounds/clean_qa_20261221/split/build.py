"""Build the clean QA split from raw MuSiQue, with no model or interim score access.

Usage: python -B build.py /workspace/arr_swarm plan/clean
In a fresh tree, only data/raw/musique_{train,dev}.jsonl are required.
Pass '-' as output directory for read-only checks.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import re
import string

RAW = {"train":"83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a",
       "dev":"15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"}
REVISION = "a7d9f9adf6191604fc67cde318ee1a86fcf7babc"
OLD_M300 = "6e16f7d1d9d4f62b10826aee5169ceec23906a297e40fe74117601259dc16edf"
OLD_TRAIN = "921212c8d059671acf78cfa71b2c8830dff61dee8194d8eef2b3bafcef22c6a2"
OLD_DEV = "84852a3ef74dbcb6a4b0222231863051c79da83f797ab5d28fd073b4c78e5123"
OLD_SEED, NEW_SEED = 20261126, 20261221
TARGET = {2:156, 3:94, 4:50}
ADDITIONAL_HISTORY = frozenset()
ASCII = str.maketrans("", "", string.punctuation)

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest_order(order):
    return sha256("\n".join(order).encode()).hexdigest()

def as_json(item):
    return (json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",",":"))+"\n").encode()

def load(path, subset):
    h = sha256()
    rows = {}
    with path.open("rb") as src:
        for line in src:
            h.update(line)
            raw = json.loads(line)
            if not raw["answerable"]:
                continue
            key = "musique:"+raw["id"]
            require(key not in rows, "duplicate source ID")
            rows[key] = raw
    require(h.hexdigest()==RAW[subset], f"{subset} source hash mismatch")
    ordered = sorted(rows)
    random.Random(OLD_SEED).shuffle(ordered)
    return rows, ordered

@lru_cache(maxsize=150000)
def norm(s):
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",s.lower().translate(ASCII)).split())

def bodies(row):
    return {norm(p["paragraph_text"]) for p in row["paragraphs"]}-{""}

def support(row):
    return {norm(p["paragraph_text"]) for p in row["paragraphs"] if p["is_supporting"]}-{""}

def hop_indices(row):
    return {item["id"] for item in row["question_decomposition"]}

def hop_count(row):
    return len(row["question_decomposition"])

def texts(q, keys, field=bodies):
    return set().union(*(field(q[k]) for k in keys))

def questions(q, keys):
    return {norm(q[k]["question"]) for k in keys}

class Near:
    """Exact inverted-index set Jaccard at or above numerator/20."""
    def __init__(self, strings, numerator):
        self.numerator = numerator
        self.words = []
        self.index = defaultdict(list)
        for t in sorted(set(strings)):
            self.add(t)
    def add(self, t):
        ws = frozenset(t.split())
        if not ws:
            return
        j = len(self.words)
        self.words.append(ws)
        for w in ws:
            self.index[w].append(j)
    def matches(self, t):
        ws = set(t.split())
        n = len(ws)
        # A qualifying pair shares >= ceil(threshold * len(query)) tokens.
        # It hits any prefix longer than the maximum number of unmatched tokens.
        a = self.numerator
        k = n - (a*n + 19)//20 + 1
        posting = sorted((self.index.get(w,()) for w in ws),key=len)[:k]
        candidates = {j for ids in posting for j in ids}
        for j in candidates:
            vs = self.words[j]
            if 20*min(n,len(vs)) < a*max(n,len(vs)):
                continue
            common = len(ws & vs)
            if 20*common >= a*(n+len(vs)-common):
                return True
        return False

class Block:
    def __init__(self, q, keys):
        self.body = Near(texts(q, keys),18)
        self.question = Near(questions(q, keys),17)
        self.hops = texts(q, keys, hop_indices)
    def reason(self, row):
        if self.question.matches(norm(row["question"])):
            return "question_85"
        if self.hops & hop_indices(row):
            return "component_id"
        if any(self.body.matches(t) for t in bodies(row)):
            return "paragraph_90"
        return None

def sample(q, keys, seed, require_unique=False):
    """Draw in ascending hop strata from sorted IDs. Keep question novelty within the sample."""
    rng = random.Random(seed)
    result = []
    near = Near([],17)
    for h,n in TARGET.items():
        group = sorted(k for k in keys if hop_count(q[k])==h)
        require(len(group)>=n, f"not enough {h}-hop candidates ({len(group)}/{n})")
        if not require_unique:
            result.extend(rng.sample(group,n))
            continue
        rng.shuffle(group)
        accepted = 0
        for key in group:
            question = norm(q[key]["question"])
            if near.matches(question):
                continue
            near.add(question)
            result.append(key)
            accepted+=1
            if accepted==n:
                break
        require(accepted==n, f"insufficient distinct {h}-hop questions ({accepted}/{n})")
    rng.shuffle(result)
    return result

def diagnostics(q, left, right):
    """Counts are questions on the right that match anything in the left group."""
    qs, docs = questions(q,left), texts(q,left)
    evidence = {k:bodies(q[k]) for k in right}
    nearq = Near(qs,17)
    pe90,pe85 = Near(docs,18),Near(docs,17)
    sub = texts(q,left,hop_indices)
    return {
        "ids":len(set(left)&set(right)),
        "exact_questions":sum(norm(q[k]["question"]) in qs for k in right),
        "questions_jaccard85":sum(nearq.matches(norm(q[k]["question"])) for k in right),
        "component_ids":sum(bool(sub & hop_indices(q[k])) for k in right),
        "exact_bodies":sum(bool(docs & x) for x in evidence.values()),
        "bodies_jaccard90":sum(any(pe90.matches(t) for t in v) for v in evidence.values()),
        "bodies_jaccard85":sum(any(pe85.matches(t) for t in v) for v in evidence.values())}

def input_row(k,row):
    return {"id":k, "question":row["question"], "evidence":[
        p["title"]+"\n"+p["paragraph_text"] for p in row["paragraphs"]]}

def label_row(k,row):
    answers = list(dict.fromkeys([row["answer"],*row["answer_aliases"]]))
    hop = row["question_decomposition"][-1]
    last = answers if hop["answer"]==row["answer"] else [hop["answer"]]
    return {"id":k,"answers":answers,"last_hop_paragraph":hop["paragraph_support_idx"],
            "last_hop_aliases":last}

def build(source):
    train_rows, training = load(source/"data/raw/musique_train.jsonl","train")
    dev_rows, development = load(source/"data/raw/musique_dev.jsonl","dev")
    q = {**train_rows, **dev_rows}
    require(len(q)==len(train_rows)+len(dev_rows),"ID shared across source splits")
    train = training[:128]
    original_dev = development[50:100]
    old300 = sample(q,dev_rows.keys()-set(train)-set(original_dev),20261207)
    require(digest_order(train)==OLD_TRAIN and digest_order(original_dev)==OLD_DEV
            and digest_order(old300)==OLD_M300, "historical order failed to match")
    old_dev_pool = set(development[:700]) | set(old300)
    old_pool = old_dev_pool | set(training[:2000]) | ADDITIONAL_HISTORY
    require(old_pool <= q.keys(),"unknown historic question ID")
    legacy_q = Near(questions(q,old_pool),17)
    blocked_train = Block(q,train)
    reason = {k:blocked_train.reason(q[k]) for k in original_dev}
    frozen = set(train+original_dev)
    dev = []
    replacements = []
    for key in original_dev:
        if reason[key] is None:
            dev.append(key)
            continue
        block = Block(q,frozen)
        candidate = next((k for k in training[2000:]
                          if k not in old_pool and k not in frozen and hop_count(q[k])==hop_count(q[key])
                          and not legacy_q.matches(norm(q[k]["question"]))
                          and not block.reason(q[k])),None)
        require(candidate is not None, "no unused development replacement found")
        dev.append(candidate)
        frozen.add(candidate)
        replacements.append(candidate)
    require(len(replacements)==6, "unexpected development replacement count")

    # No labels, scores, passages' support status or outcomes are used to rank candidates.
    blocked = Block(q,frozen)
    valid = []
    removed = Counter()
    for k,row in dev_rows.items():
        why = ("prior_id" if k in old_pool else
               "prior_question_85" if legacy_q.matches(norm(row["question"])) else
               blocked.reason(row))
        if why:
            removed[why]+=1
        else:
            valid.append(k)
    held = sample(q,valid,NEW_SEED,True)
    split = {"train":train,"dev":dev,"held":held}
    pairs = {a+"_to_"+b:diagnostics(q,split[a],split[b]) for a,b in combinations(split,2)}
    for name,check in pairs.items():
        require(not any(v for k,v in check.items() if k!="bodies_jaccard85"),
                f"leakage in {name}: {check}")
    require(len(set(train+dev+held))==478, "partition size or uniqueness mismatch")
    require(not set(held)&old_pool and not any(legacy_q.matches(norm(q[k]["question"])) for k in held),
            "historical exposure detected")
    files = {"split.json":as_json(split)}
    for section,keys in split.items():
        files[section+".inputs.jsonl"] = b"".join(as_json(input_row(k,q[k])) for k in keys)
        files[section+".labels.jsonl"] = b"".join(as_json(label_row(k,q[k])) for k in keys)
    audit = {"schema":1,"dataset":"voidful/MuSiQue","revision":REVISION,
             "raw_sha256":RAW,"old_shuffle_seed":OLD_SEED,"old_m300_seed":20261207,
             "held_seed":NEW_SEED,"excluded_ids":len(old_pool),
             "excluded_dev_ids":len(old_dev_pool),"excluded_train_pool":2000,
             "historical_development_replacements":len(replacements),
             "replaced_old_dev_by_reason":dict(Counter(filter(None,reason.values()))),
             "historic_checksums":{"train":OLD_TRAIN,"dev":OLD_DEV,"m300":OLD_M300},
             "held_rejections_first_match":dict(removed),
             "eligible_by_hops":dict(Counter(hop_count(q[k]) for k in valid)),
             "counts":{name:len(group) for name,group in split.items()},
             "hop_counts":{name:dict(Counter(hop_count(q[k]) for k in group))
                           for name, group in split.items()},
             "checks":pairs,
             "ids_sha256":{name:digest_order(group) for name,group in split.items()},
             "files_sha256":{name:sha256(b).hexdigest() for name,b in files.items()},
             "within_held_distinct_normalized_bodies":len(texts(q,held)),
             "within_held_paragraph_occurrences":sum(len(q[k]["paragraphs"]) for k in held),
             "legacy_overlap":{}}
    for name,keys in [("old_50",original_dev),("old_300",old300),("all_legacy_dev_pools",old_dev_pool)]:
        old_bodies = texts(q,keys)
        old_support = texts(q,keys,support)
        prior_hops = texts(q,keys,hop_indices)
        audit["legacy_overlap"][name] = dict(
            same_id=len(set(held)&set(keys)),
            exact_question=len(questions(q,held)&questions(q,keys)),
            any_body=sum(bool(bodies(q[k])&old_bodies) for k in held),
            shared_support_body=sum(bool(support(q[k])&old_support) for k in held),
            shared_component=sum(bool(hop_indices(q[k])&prior_hops) for k in held))
    files["split_audit.json"] = as_json(audit)
    return files, audit

def write_files(dest, files):
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    for name,data in files.items():
        target = dest/name
        if target.exists() or target.is_symlink():
            require(target.is_file() and not target.is_symlink() and target.read_bytes()==data,
                    f"refusing to replace {name} with different data")
    for name,data in files.items():
        target = dest/name
        if target.exists():
            continue
        with target.open("xb") as f:
            f.write(data)
        require(target.read_bytes()==data, f"readback mismatch for {name}")

if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("outputdir")
    a = p.parse_args()
    files,audit = build(a.source)
    if a.outputdir != "-":
        write_files(Path(a.outputdir), files)
    print(json.dumps(audit,indent=2,sort_keys=True))
