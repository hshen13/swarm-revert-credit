"""Paired first-update audit for fit50. No labels, text, or per-action IDs in the report.

python -B audit50/paired50.py [wiki|musique|hotpot] [seed]
python -B audit50/paired50.py --dataset musique --seed 2
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from . import drift
else:
    import drift

J = Path(__file__).resolve().parents[1]
FIT = Path("/dev/shm/arr_swarm_extend46/fit50")
MODES = {"F-CS":"D","S":"H","R0":"P","RD":"P"}
ORDER = ("D","H","P","G")
DATASETS = ("wiki","musique","hotpot")
PATH = "trainer_union50"


class AuditError(Exception):
    """Only static strings from this script may be serialized."""


def require(condition, message):
    if not condition:
        raise AuditError(message)


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,
                             allow_nan=False).encode()).hexdigest()


def load_committed(ds,arm,seed):
    worker = FIT/ds
    head = f"{arm}-s{seed}"
    home = worker/"results/clean_train"/head/"update_1"
    require(home.resolve()==home,"noncanonical work directory")
    path = home/"summary.json"
    require(path.resolve()==path,"noncanonical summary")
    raw = path.read_bytes()
    summary = json.loads(raw)
    require((summary["arm"],summary["step"],summary["seed_index"],summary["rollouts"])==
            (arm,1,seed,64) and len(summary["optimizer_steps"])==8,"wrong or unfinished update")
    files = summary["files"]
    needed = {"rollout.json","scores.json","advantages.json"}
    require(needed<=set(files),"uncommitted inputs")
    records = {}
    for name,h in files.items():
        f = home/name
        require(f.resolve()==f and f.is_relative_to(home),"noncanonical artifact path")
        b = f.read_bytes()
        require(sha256(b).hexdigest()==h,"artifact hash mismatch")
        if name in needed:
            records[name] = json.loads(b)
    require(path.read_bytes()==raw,"summary changed during audit")
    scores = records["scores.json"]
    rows = records["rollout.json"]["rows"]
    outputs = records["advantages.json"]["outputs"]
    require(len(rows)==len({r["episode"] for r in rows})==64 and
            {r["episode"] for r in rows}==set(scores["factual"]),"rollout inventory")
    require(scores["arm"]==arm and scores["trajectory_sha256"]==digest(rows),"score trajectory mismatch")
    # A head need not have finished update 8. If its complete receipt is present,
    # also check the earlier first-step commitments against that independent record.
    receipt = J/"fit50/verified"/ds/(head+".json")
    if receipt.exists():
        proof = drift.read(receipt)
        require((proof["run"],proof["dataset"],proof["backend"])==(head,ds,PATH) and
                proof["union_sha256"]==scores["scoring"]["union_sha256"] and
                proof["initial"]==summary["before"]["weights"],"inconsistent final receipt")
        for name,h in {**files,"summary.json":sha256(raw).hexdigest()}.items():
            require(proof["files"][(home/name).relative_to(worker).as_posix()]==h,"receipt hash mismatch")
    return summary,rows,scores,outputs


def physical(sc):
    flat,index,batches = sc["union_calls"],sc["union_index"],sc["microbatches"]
    require(sc["scorer_stack"]["backend"]==PATH and set(sc["score_paths"])=={PATH},
            "wrong scoring backend")
    require(digest([flat,index,batches])==sc["union_sha256"],"union fingerprint mismatch")
    require(set(index)==set(ORDER) and flat,"incomplete union")
    hashes = [c["inputs_sha256"] for c in flat]
    require(len(set(hashes))==len(flat) and all(re.fullmatch("[0-9a-f]{64}",x) for x in hashes),
            "duplicate or missing physical input")
    for c in flat:
        n,m = c["prompt_tokens"],c["completion_tokens"]
        require(type(n) is int and type(m) is int and n>0 and n+m<=40960 and
                len(c["tokens"])==m>0 and all(math.isfinite(x) and x<=1e-6 for x in c["tokens"]),
                "invalid physical score")
    require(all(sum(c[k] for c in flat)==sc[k] for k in ("prompt_tokens","completion_tokens")),
            "physical token totals")
    first_seen = {}
    for mode in ORDER:
        for aliases in index[mode]:
            require(bool(aliases),"empty alias group")
            for i in aliases:
                require(type(i) is int and 0<=i<len(flat) and first_seen.setdefault(i,len(first_seen))==i,
                        "out-of-range or noncanonical union index")
    require(len(first_seen)==len(flat),"unreferenced physical calls")
    lengths = [c["prompt_tokens"]+c["completion_tokens"] for c in flat]
    queue = sorted(range(len(flat)),key=lengths.__getitem__,reverse=True)
    layout = {}
    for batch in batches:
        require(queue and batch,"extra or empty microbatch")
        take = min(8,max(1,3584//lengths[queue[0]]))
        require(batch==queue[:take],"unexpected physical packing")
        del queue[:take]
        shape = (len(batch),max(lengths[i] for i in batch),max(flat[i]["completion_tokens"] for i in batch))
        members = tuple(hashes[i] for i in batch)
        for rank,i in enumerate(batch):
            layout[i] = (shape,rank,members)
    require(not queue,"unfinished physical scoring")
    return flat,index,layout


def unpack(ds,arm,seed):
    summary,rows,scores,outputs = load_committed(ds,arm,seed)
    sc = scores["scoring"]
    flat,index,physical_layout = physical(sc)
    schedule,posts,factual = [],[],[]
    for row in rows:
        ep = row["episode"]
        factual.append(len(schedule))
        schedule.append(("factual",ep))
        for c in row["waves"][-1]["board"]:
            slot = (ep,c["wave"],c["reader"])
            schedule.append(("edit",slot))
            posts.append(slot)
    require(len(set(posts))==len(posts) and list(map(drift.action,scores["edits"]))==posts,
            "wrong edit order")
    n = len(schedule)
    require(len(index["D"])==len(index["H"])==n and len(index["P"])>=n and
            len(index["G"])==len(rows),"union board counts")
    for i,j in enumerate(factual):
        require(all(index[k][j]==index["G"][i] for k in ("D","H","P")),"factual projection mismatch")
        stop = factual[i+1] if i+1<len(factual) else n
        for k in ("D","H","P"):
            require(all(len(g)==len(index["G"][i]) for g in index[k][j:stop]),"alias count changed")
    if MODES[arm]=="P":
        positions = {slot:j for j,(kind,slot) in enumerate(schedule) if kind=="edit"}
        for edit in scores["edits"]:
            if edit.get("correction") is not None:
                slot = drift.action(edit)
                pos = positions[slot]
                schedule.append(("correction",slot))
                require(len(index["P"][len(schedule)-1])==len(index["P"][pos]),"correction aliases")
    logical = index[MODES[arm]]
    require(len(logical)==len(schedule)==len(sc["score_paths"])==len(sc["trainer_calls"])==
            len(sc["log_scores"]),"logical schedule length")
    seqs,layout = [],{}
    for key,ids,calls,logs in zip(schedule,logical,sc["trainer_calls"],sc["log_scores"],strict=True):
        require(calls==[flat[i] for i in ids] and len(logs)==len(ids),"incorrect logical projection")
        for alias,(i,lp) in enumerate(zip(ids,logs,strict=True)):
            require(math.fsum(flat[i]["tokens"])==lp,"logical log score")
            layout[len(seqs)] = physical_layout[i]
            seqs.append((key,alias,flat[i],lp))
    return dict(summary=summary,rows=rows,scores=scores,outputs=outputs,posts=posts,
                seqs=seqs,layout=layout,schedule=schedule)


def counts(sc):
    flat = sc["union_calls"]
    def cost(calls):
        return dict(sequences=len(calls),prompt_tokens=sum(c["prompt_tokens"] for c in calls),
                    completion_tokens=sum(c["completion_tokens"] for c in calls))
    ans = {"physical":dict(cost(flat),microbatches=len(sc["microbatches"])),"logical":{}}
    for k in ORDER:
        index = sc["union_index"][k]
        ans["logical"][k] = dict(cost([flat[i] for g in index for i in g]),boards=len(index),
                                 multi_alias_boards=sum(len(g)>1 for g in index))
    return ans


def verify(ds,seed,result):
    issues = result["violations"]
    def enforce(ok,issue):
        if not ok:
            issues.append(issue)
    arms = {}
    for arm in MODES:
        result["stage"] = "committed_"+arm
        arms[arm] = unpack(ds,arm,seed)
    result["stage"] = "pairing"
    base = arms["R0"]
    fingerprints = {x["scores"]["scoring"]["union_sha256"] for x in arms.values()}
    result["same_union"] = len(fingerprints)==1
    enforce(result["same_union"],"different union signatures across arms")
    if result["same_union"]:
        result["union_sha256"] = next(iter(fingerprints))
        result["cost"] = counts(base["scores"]["scoring"])
    result["same_initial_weights"] = all(x["summary"]["before"]["weights"]==
        base["summary"]["before"]["weights"] for x in arms.values())
    enforce(result["same_initial_weights"],"initial weights differ")
    for other in arms.values():
        require(base["posts"]==other["posts"] and all(
            (x["episode"],x["problem"],x["waves"][-1]["board"])==
            (y["episode"],y["problem"],y["waves"][-1]["board"])
            for x,y in zip(base["rows"],other["rows"],strict=True)),"rollout identity or final board mismatch")
        require(len(base["outputs"])==len(other["outputs"]) and
            all(all(x.get(k)==y.get(k) for k in ("episode","problem","action","seed","text","wave","reader"))
                for x,y in zip(base["outputs"],other["outputs"],strict=True)),"sampled actions mismatch")
        enforce(base["scores"]["factual"]==other["scores"]["factual"],"factual probabilities differ")
    result["same_sampled_calls_and_final_boards"] = True
    hard,repaired = set(),set()
    for e,g in zip(base["scores"]["edits"],arms["RD"]["scores"]["edits"],strict=True):
        require(e["trace"]==g["trace"],"different trigger traces")
        if len(e["trace"]["cone"])>1:
            hard.add(drift.action(e))
        changed = len(e["trace"]["rd"]["removed"])>1
        require((e.get("correction") is not None)==(g.get("correction") is not None)==changed,
                "correction schedule and trigger trace disagree")
        if changed:
            repaired.add(drift.action(e))
    require(repaired<=hard,"correction outside original cone")
    result["hard_cascades"] = len(hard)
    result["after_readmission_cascades"] = len(repaired)
    enforce(base["scores"]["edits"]==arms["RD"]["scores"]["edits"],"R0/RD edit scores differ")
    for key,left,right,cascade in (("F_CS_vs_S","F-CS","S",hard),("R0_vs_RD","R0","RD",repaired)):
        result["stage"] = key
        pair = drift.compare(arms[left],arms[right],cascade)
        result[key] = pair
        for group in ("factual","edit_non_cascade") if left=="F-CS" else ("all",):
            enforce(pair["teacher"][group]["different_input"]==0,key+" unmatched inputs in "+group)
        teacher = pair["teacher"]["all"]
        enforce(teacher["same_input_token_logp"]["changed"]==0 and
                teacher["same_input_logp"]["changed"]==0,key+" matched likelihood drift")
        enforce(teacher["ordered_batch_inputs_changed"]["same_input"]==0 and
                teacher["shape_changed"]["same_input"]==0 and teacher["row_changed"]["same_input"]==0,
                key+" matched physical layout drift")
        for group in ("posted_non_cascade","unposted","answerers"):
            enforce(pair["advantages"][group]["changed"]==0,key+" unexpected advantage in "+group)
    result["stage"] = "completed"


def run(ds,seed):
    out = J/"audit50"/f"paired-{ds}-s{seed}.json"
    result = dict(dataset=ds,seed_index=seed,step=1,rollouts=64,backend=PATH,
                  scope="Four committed first updates. Logical likelihoods count every target alias.",
                  delta="Right minus left. Exact comparisons of recorded log probabilities and advantages.",
                  definitions=dict(F_CS_vs_S="original cone",R0_vs_RD="surviving cascade after re-admission",
                                   plans="D direct, H recursive, P paired, G factual only"),
                  violations=[])
    try:
        verify(ds,seed,result)
    except AuditError as exc:
        result["violations"].append(str(exc))
    except Exception as exc:
        # Never serialize input names, raw exceptions, or task identifiers.
        result["violations"].append("invalid or incomplete input: "+type(exc).__name__)
    result["passed"] = not result["violations"]
    blob = (json.dumps(result,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    if out.is_symlink():
        raise RuntimeError("unexpected symlink")
    if out.exists():
        if out.read_bytes()!=blob:
            raise RuntimeError("prior audit differs, retain all versions")
    else:
        with out.open("xb") as stream: stream.write(blob)
    print("paired audit",ds,seed,"pass" if result["passed"] else "failed",result["stage"])
    return 0 if result["passed"] else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",nargs="?",choices=DATASETS)
    p.add_argument("seed",nargs="?",type=int)
    p.add_argument("--dataset",choices=DATASETS,dest="specified_ds")
    p.add_argument("--seed",type=int,dest="specified_seed")
    a = p.parse_args()
    ds = a.specified_ds or a.dataset or "wiki"
    seed = a.specified_seed if a.specified_seed is not None else (1 if a.seed is None else a.seed)
    if a.specified_ds and a.dataset and a.dataset!=ds or a.seed is not None and a.seed!=seed:
        p.error("conflicting dataset or seed")
    if not 1<=seed<=(5 if ds=="musique" else 3):
        p.error("seed outside declared run plan")
    return run(ds,seed)


if __name__=="__main__":
    sys.exit(main())
