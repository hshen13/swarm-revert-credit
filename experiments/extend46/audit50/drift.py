"""Compare update 1 at common initialization. Read training records only.

Run from extend46 with python -B audit50/drift.py. Only anonymous aggregate
counts and moments are published. An input is a prompt plus a target alias.
"""
from collections import Counter, defaultdict
from pathlib import Path
from hashlib import sha256
import json
import math

J = Path(__file__).resolve().parents[1]
ROOT = Path("/dev/shm/arr_swarm_extend46/fit48/wiki/results/clean_train")
DEST = J / "audit50/drift.json"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def action(r):
    return r["episode"],r.get("wave"),r.get("reader")


def records(arm):
    loc = ROOT/(arm+"-s1")/"update_1"
    s = read(loc/"summary.json")
    check((s["arm"],s["step"],s["seed_index"])==(arm,1,1),"wrong training batch")
    for f,h in s["files"].items():
        check(sha256((loc/f).read_bytes()).hexdigest()==h,"invalid summary hash")
    scores = read(loc/"scores.json")
    rows = read(loc/"rollout.json")["rows"]
    outputs = read(loc/"advantages.json")["outputs"]
    check(scores["arm"]==arm and set(scores["scoring"]["score_paths"])=={"trainer_forward48"},
          "wrong scoring method")
    check(len(rows)==len(set(r["episode"] for r in rows))==64,"not a paired 64-rollout block")
    check(set(scores["factual"])=={r["episode"] for r in rows},"missing factual")
    schedule,posts = [],[]
    for row in rows:
        ep = row["episode"]
        schedule.append(("factual",ep))
        for c in row["waves"][-1]["board"]:
            key = ep,c["wave"],c["reader"]
            posts.append(key)
            schedule.append(("edit",key))
    check(len(posts)==len(set(posts)) and posts==list(map(action,scores["edits"])),"edit order")
    for e in scores["edits"]:
        if e.get("correction") is not None:
            schedule.append(("correction",action(e)))
    sc = scores["scoring"]
    seqs,layout = [],{}
    for key,group,logs in zip(schedule,sc["trainer_calls"],sc["log_scores"],strict=True):
        check(bool(group),"empty likelihood group")
        for alias,(call,lp) in enumerate(zip(group,logs,strict=True)):
            check(len(call["tokens"])==call["completion_tokens"]>0 and
                  all(math.isfinite(t) and t<=1e-6 for t in call["tokens"]) and
                  math.fsum(call["tokens"])==lp,"token log probability mismatch")
            seqs.append((key,alias,call,lp))
    for batch in sc["microbatches"]:
        members = [seqs[i][2] for i in batch]
        shape = (len(batch),max(c["prompt_tokens"]+c["completion_tokens"] for c in members),
                 max(c["completion_tokens"] for c in members))
        signature = tuple(c["inputs_sha256"] for c in members)
        for rank,i in enumerate(batch):
            check(i not in layout,"duplicate teacher position")
            layout[i] = (shape,rank,signature)
    check(sorted(layout)==list(range(len(seqs))),"incomplete microbatch schedule")
    return dict(summary=s,rows=rows,outputs=outputs,scores=scores,posts=posts,
                seqs=seqs,layout=layout,schedule=schedule)


def delta_stats(deltas):
    return dict(n=len(deltas),changed=sum(d!=0 for d in deltas),
                gt_1e_6=sum(abs(d)>1e-6 for d in deltas),
                gt_1e_3=sum(abs(d)>1e-3 for d in deltas),
                gt_1e_2=sum(abs(d)>1e-2 for d in deltas),
                sum_abs=math.fsum(map(abs,deltas)),max_abs=max(map(abs,deltas),default=0.),
                sum_signed=math.fsum(deltas))


def teacher(rows):
    # Entries are aligned by episode, board edit and alias index, never by
    # coincidental cross-position equality of the same prompt.
    same = [r for r in rows if r["equal"]]
    group = defaultdict(list)
    for x in rows:
        group[x["group"]].append(x)
    seq = [r["dlp"] for r in same]
    tok = [d for x in same for d in x["dt"]]
    out = dict(board_groups=len(group),groups_all_inputs_same=sum(all(r["equal"] for r in g)
                for g in group.values()),sequences=len(rows),same_input=len(same),
               different_input=len(rows)-len(same),same_input_logp=delta_stats(seq),
               same_input_token_logp=delta_stats(tok),
               same_input_sequences_any_token_changed=sum(any(x["dt"]) for x in same),
               same_input_groups_any_token_changed=len({x["group"] for x in same if any(x["dt"])}))
    for name in ("shape_changed","row_changed","ordered_batch_inputs_changed"):
        out[name] = dict(same_input=sum(x[name] for x in same),
                         logp_changed=sum(x[name] and x["dlp"]!=0 for x in same),
                         any_token_changed=sum(x[name] and any(x["dt"]) for x in same))
    return out


def advantages(rows):
    diffs = [y["advantage"]-x["advantage"] for x,y in rows]
    changed = [(x,y) for x,y in rows if x["advantage"]!=y["advantage"]]
    return dict(**delta_stats(diffs),
        zero_to_nonzero=sum(x["advantage"]==0 for x,y in changed),
        nonzero_to_zero=sum(y["advantage"]==0 for x,y in changed),
        sign_reversals=sum(x["advantage"]*y["advantage"]<0 for x,y in changed),
        affected_episodes=len({x["episode"] for x,y in changed}),
        affected_questions=len({x["problem"] for x,y in changed}))

def compare(a,b,cascade):
    check(a["schedule"]==b["schedule"],"misaligned teacher schedule")
    check(a["scores"]["binary_policy"]==b["scores"]["binary_policy"],"different answer gates")
    kinds = ("all","factual","edit_non_cascade","edit_cascade","correction")
    teacher_rows = {k:[] for k in kinds}
    changed_fact,changed_edit = set(),set()
    for i,(left,right) in enumerate(zip(a["seqs"],b["seqs"],strict=True)):
        group,alias,x,lx = left
        check((group,alias)==right[:2],"different group or alias index")
        y,ly = right[2:]
        stage,slot = group
        if stage=="edit":
            stage = "edit_cascade" if slot in cascade else "edit_non_cascade"
        row = dict(group=group,equal=x["inputs_sha256"]==y["inputs_sha256"])
        if row["equal"]:
            check((x["prompt_tokens"],x["completion_tokens"])==
                  (y["prompt_tokens"],y["completion_tokens"]),"inconsistent matched lengths")
            before,after = a["layout"][i],b["layout"][i]
            row.update(dlp=ly-lx,dt=[v-u for u,v in zip(x["tokens"],y["tokens"],strict=True)],
                       shape_changed=before[0]!=after[0],row_changed=before[1]!=after[1],
                       ordered_batch_inputs_changed=before[2]!=after[2])
            if lx!=ly:
                if stage=="factual":
                    changed_fact.add(slot)
                elif stage.startswith("edit"):
                    changed_edit.add(slot)
        teacher_rows["all"].append(row)
        teacher_rows[stage].append(row)

    kinds = ("all","readers","posted_cascade","posted_non_cascade","unposted",
             "answerers","all_except_cascades","posted_non_cascade_or_answerer")
    adv = {k:[] for k in kinds}
    posts = set(a["posts"])
    seen = set()
    origins = Counter(dict(factual_only=0,edit_only=0,both=0,neither=0))
    for u,v in zip(a["outputs"],b["outputs"],strict=True):
        check(set(u)==set(v) and all(u[k]==v[k] for k in u if k!="advantage"),
              "different sampled action or order")
        check(all(math.isfinite(r["advantage"]) for r in (u,v)),"nonfinite advantage")
        row = (u,v)
        key = action(u)
        adv["all"].append(row)
        if u.get("reader") is None:
            stage = "answerers"
        else:
            adv["readers"].append(row)
            if key in posts:
                check(key not in seen,"repeated posted action")
                seen.add(key)
                stage = "posted_cascade" if key in cascade else "posted_non_cascade"
            else:
                stage = "unposted"
        adv[stage].append(row)
        if stage!="posted_cascade":
            adv["all_except_cascades"].append(row)
        if stage in ("posted_non_cascade","answerers"):
            adv["posted_non_cascade_or_answerer"].append(row)
            if u["advantage"]!=v["advantage"]:
                f = u["episode"] in changed_fact
                e = key in changed_edit
                origins["both" if f and e else "factual_only" if f else "edit_only" if e else "neither"] += 1
    check(seen==posts,"missing posted action")
    report = {k:advantages(rows) for k,rows in adv.items()}
    total = report["all"]["sum_abs"]
    return dict(same_after_update=a["summary"]["after"]==b["summary"]["after"],
                same_microbatch_indices=a["scores"]["scoring"]["microbatches"]==
                                        b["scores"]["scoring"]["microbatches"],
                teacher={k:teacher(rows) for k,rows in teacher_rows.items()},
                advantages=report,noncascade_joint_occurrence_with_changed_sequence_logp=dict(origins),
                noncascade_fraction_of_abs_delta=report["all_except_cascades"]["sum_abs"]/total
                    if total else None)


def main():
    arms = {k:records(k) for k in ("F-CS","S","R0","RD")}
    base = arms["R0"]
    for other in arms.values():
        check(base["summary"]["before"]==other["summary"]["before"],"initial weights differ")
        check(base["posts"]==other["posts"] and
              all((x["episode"],x["problem"],x["waves"][-1]["board"])==
                  (y["episode"],y["problem"],y["waves"][-1]["board"])
                  for x,y in zip(base["rows"],other["rows"],strict=True)),
              "rollouts do not match")
        check(len(base["outputs"])==len(other["outputs"]) and
              all(all(x.get(k)==y.get(k) for k in ("episode","action","seed","text","wave","reader"))
                  for x,y in zip(base["outputs"],other["outputs"],strict=True)),
              "sampled calls differ across arms")
    hard,repair = set(),set()
    for e,g in zip(base["scores"]["edits"],arms["RD"]["scores"]["edits"],strict=True):
        check(e["trace"]==g["trace"],"paired traces differ")
        if len(e["trace"]["cone"])>1:
            hard.add(action(e))
        if e["correction"] is not None:
            repair.add(action(e))
    check(repair<=hard,"unexpected correction")
    report = dict(dataset="2WikiMultiHopQA",seed_index=1,step=1,rollouts=64,
        same_initial_weights=True,same_sampled_calls_and_final_boards=True,
        delta="right minus left. Magnitudes are raw before optimizer weighting.",
        scope="One paired initial training update only. No evaluation outcomes or population inference.",
        definitions=dict(same_input="identical prompt and target IDs at the same board/alias position",
             shape="microbatch size, maximum full length, maximum target length",
             cascade="F-CS/S uses original trigger cone; R0/RD uses actual correction after re-admission",
             joint_occurrence="changed matched sequence sums on factual and edited inputs, not causal attribution",
             threshold="strictly greater absolute differences; exact comparisons include zero-to-nonzero"),
        F_CS_vs_S=compare(arms["F-CS"],arms["S"],hard),
        R0_vs_RD=compare(base,arms["RD"],repair))
    payload = (json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if DEST.exists():
        check(DEST.read_bytes()==payload,"different prior report")
    else:
        with DEST.open("xb") as f:
            f.write(payload)
    print("Verified paired training batch and wrote aggregate drift report.")


if __name__=="__main__":
    main()

