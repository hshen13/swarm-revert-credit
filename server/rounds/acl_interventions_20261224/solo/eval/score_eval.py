"""Label-aware phase, invoked after generation. No model or GPU initialization."""
from statistics import mean, median
from clean_io import check, commit, digest, lines, predictions, read, sha, stats, checkpoint_digest
from run_eval import first_deal, parse_single, reference, classify
from swarm.scoring import qa_normalize as norm, score
from swarm.ours_v3 import check_answer
from swarm.ours_a13_relay import episode


def replay(item,raw,trained):
    hands=first_deal(item)
    check(digest(hands)==raw["allocation_sha256"], "incorrect deal")
    calls=iter(raw["generated_calls"])
    flow=episode(item,16,triggered_relay=True,initial_board=(),score_outcome=False,train_answerer=trained)
    requests=next(flow)
    while True:
        wave=int(requests[0].action.split(":")[1])
        entry=raw["waves"][wave-1]
        data=([entry["answerer"]] if requests[0].action.endswith(":answerer")
              else [w["call"] for w in entry["readers"]])
        for req,call in zip(requests,data,strict=True):
            meta=next(calls)
            check(meta["problem"]==item.id and req.action==meta["action"]==call["action"]
                  and req.seed==meta["seed"]==call["seed"] and req.cap==meta["cap"]==call["cap"]
                  and not meta["thinking"] and meta["adapter"]==trained,
                  "router, seed, adapter or token cap drift")
        try:
            requests=flow.send(data)
        except StopIteration as finished:
            verified=finished.value
            break
    check(next(calls,None) is None,"unconsumed reader calls")
    check(verified["waves"]==raw["waves"],"inconsistent replay of card acceptance, routing or board")
    check(verified["answer"]==check_answer(raw["waves"][-1]["answerer"]["text"])==raw["answer"],
          "swarm parse mismatch")
    return verified["answer"]


def row_score(item,gold,raw,plan):
    aliases=gold["answers"]
    check(item.id==gold["id"]==raw["problem"] and aliases and all(isinstance(a,str) for a in aliases),
          "ID or answer set mismatch")
    detail={}
    if plan["mode"]=="swarm":
        answer=replay(item,raw,plan["adapter"] is not None)
        cards=raw["waves"][-1]["board"]
        values=set(map(norm,aliases))
        hop_aliases=set(map(norm,gold["last_hop_aliases"]))-{""}
        target=gold["last_hop_paragraph"]
        check(isinstance(target,int) and 0<=target<len(item.evidence),"invalid hop label")
        detail["exact_first_wave"]=min((c["wave"] for c in cards if norm(c["value"]) in values),default=0)
        detail["hop_first_wave"]=min((c["wave"] for c in cards if c["paragraph"]==target and
            any(" "+a+" " in " "+norm(c["value"])+" " for a in hop_aliases)),default=0)
        detail["accepted_cards"]=len(cards)
        detail["reader_calls"]=sum(len(w["readers"]) for w in raw["waves"])
    else:
        call=raw["call"]
        req=reference(item,plan["mode"],plan["cap"])
        check(call["problem"]==item.id and call["seed"]==req.seed and call["thinking"]==req.thinking
              and call["cap"]==req.cap and digest(call["completion_ids"])==call["completion_sha256"]
              and len(call["completion_ids"])==call["completion_tokens"],"reference mismatch")
        answer=parse_single(call)
        detail["unclosed_reasoning"]=raw["unclosed_reasoning"]
    check((answer is not None)==raw["parsable"] and answer==raw["answer"], "answer parse mismatch")
    em,f1=score(answer,aliases,"T1")
    check(em==float(answer is not None and norm(answer) in set(map(norm,aliases))), "EM disagreement")
    keep=("problem","seconds","wall_seconds_per_item","cut","cut_calls","calls","parsable",
          "prompt_tokens","completion_tokens","cached_prompt_tokens")
    return {k:raw[k] for k in keep} | detail | {"em":int(em),"f1":f1}


def score_saved(args,role,source,items):
    plan,records=predictions(args.out)
    check(plan["arm"]==args.arm and plan["role"]==role and plan["ids"]==[x.id for x in items]
          and plan["inputs_sha256"]==sha(source) and plan["split_sha256"]==sha(args.split),
          "refusing scores for a different set of predictions")
    check(read(args.out/"generated.json")["stack_sha256"]==sha(args.out/"stack.json"),"engine metadata changed")
    if args.checkpoint is not None:
        check(plan["adapter"]==checkpoint_digest(args.checkpoint),"adapter drift")
    labels=args.split.parent/f"{role}.labels.jsonl"
    source_digest=sha(labels)
    z=list(lines(labels))
    gold={r["id"]:r for r in z}
    check(len(z)==len(gold) and set(gold)==set(read(args.split)[role]),"mismatched reference set")
    scored=[row_score(item,gold[item.id],row,plan) for item,row in zip(items,records,strict=True)]
    check(source_digest==sha(labels),"changed labels")
    summary={"arm":args.arm,"role":role,"plan_id":digest(plan),
             "predictions_sha256":sha(args.out/"generated.json"),"labels_sha256":source_digest,
             "correct":sum(r["em"] for r in scored),"em":mean(r["em"] for r in scored),
             "f1":mean(r["f1"] for r in scored),"median_seconds":median(r["seconds"] for r in scored),
             **stats(scored),"rows":scored}
    commit(args.out/"scores.json",summary)
    print(f"{args.arm}: {summary['correct']}/{summary['n']}, F1={summary['f1']:.5f}",flush=True)
