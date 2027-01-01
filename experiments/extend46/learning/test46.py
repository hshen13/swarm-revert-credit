"""CPU-only differential tests. Synthetic documents, actual routing and credit, mocked log scores."""
import argparse
import ast
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import string
from tempfile import TemporaryDirectory
from types import SimpleNamespace


from install import CORE, D, FULL, NEW, ORIGINAL, OVERLAP, check as require, consume, modify


def extract(src, names, ns):
    nodes = []
    for n in ast.parse(src).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names:
            nodes.append(n)
        elif isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in names:
            nodes.append(n)
    require(len(nodes) == len(names), "missing test targets "+str(names))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<pinned-functions>", "exec"), ns)




def load_cpu(originals, mods):
    verify = {"__name__": "independent_verifier"}
    exec(compile(mods["train/verify_train.py"], "verify_train.py", "exec"), verify)
    v = SimpleNamespace(**verify)
    ns = dict(defaultdict=defaultdict, re=re, string=string, dataclass=dataclass,
              sha256=hashlib.sha256, json=json, exp=math.exp, fsum=math.fsum, GROUP_SIZE=4)
    for k, functions in [
        ("scoring", {"qa_normalize"}),
        ("ours_v4", {"Sentence","VALUE_CARD","SENTENCES","sentences","contains","repeated_value","check_card"}),
        ("ours_a21", {"trigger_parents","cone","candidate","aliases_on_board"}),
        ("ours_v4_credit", {"reader_writes"}),
        ("ours_a22", {"synchronized_reward","answerer_actions"}),
        ("ours_a21_response", {"sync_query","probabilities","board_queries"}),
        ("ours_a25_train", {"advantages","group_advantages","UNGATED_ARMS","GROUP_ARMS"}),
    ]:
        extract(originals[k+".py"], functions, ns)
    ns["stage_d"] = SimpleNamespace(reader_writes=ns["reader_writes"])
    ns["law"] = SimpleNamespace(cone=ns["cone"], candidate=ns["candidate"],
                                aliases_on_board=ns["aliases_on_board"],
                                stage_d=ns["stage_d"], request_ids=lambda t,request:request)
    ns["a22"] = SimpleNamespace(answerer_actions=ns["answerer_actions"])
    ns["final_board_request"] = lambda item, row, cards: cards
    ns["legacy"] = ns["advantages"]
    # Replace relative imports by references to the same frozen functions.
    class Local(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            return None if node.level else node
    tree = Local().visit(ast.parse(mods["code/swarm/learning46.py"]))
    exec(compile(tree, "learning46.py", "exec"), ns)
    return ns, v


def example(v, ident, docs, responses, answer="Paris"):
    """Build actual 16-reader routing with independent validator and synthetic calls."""
    q = dict(id=ident, question="Which city?", evidence=["Blank\nNothing useful."]*16)
    hands = v.hands_for(q)
    for j, doc in docs.items():
        q["evidence"][hands[j][0]] = doc
    task = SimpleNamespace(question=q["question"],evidence=q["evidence"],supporting=(),
                           policy_evidence_indices=lambda width:hands)
    aliases = [answer]
    item = SimpleNamespace(policy_input=lambda:task,answers=aliases,question=q["question"])
    ep = "epoch-"+ident
    def call(role, text):
        action = f"wave:{wave}:"+role
        return dict(text=text,episode=ep,action=action,cap=16 if role=="answerer" else 32,
                    seed=v.stable(v.SEED,ep,action),temperature=.7,thinking=False,completion_tokens=1,
                    completion_ids=[7],sample_logprobs=[-1.],prompt_ids=[1],prompt_tokens=1,cached_prompt_tokens=0)
    waves,board=[],[]
    for wave in range(1,6):
        triggers = [v.triggers(board,wave,j,h,q["evidence"]) for j,h in enumerate(hands)]
        slots = [j for j in range(16) if wave == 1 or triggers[j]]
        final = not slots or wave==5
        answerer = call("answerer","ANSWER: " + answer if final else "MORE") if wave>=3 or final else None
        readers,new=[],[]
        for r in slots if not final else []:
            text=responses.get((wave,r),"NONE")
            c = call("reader:"+str(r), text)
            status,raw = v.card(text,r,hands[r],q["evidence"],board,new)
            posted = status=="posted"
            if posted:
                new.append(dict(raw,wave=wave,share=r))
            readers.append(dict(reader=r,share=r,call=c,posted=posted,check=status,card=raw,used=True,
                                triggers=triggers[r],share_chars=len(q["evidence"][hands[r][0]])))
        waves.append(dict(wave=wave,board_before=board,board=board+new,readers=readers,answerer=answerer,
                          final_answerer=final,answerer_samples=[answerer] if answerer else []))
        board=board+new
        if final:
            break
    row = dict(episode=ep,problem=ident,waves=waves,answer=answer,em=1,f1=1,parsable=True,share_count=16)
    v.route(v.factual_calls(row),q,aliases,ep,0,hands,row=row,prompts=v.PromptCheck(None))
    return row,item,(q,aliases)


def examples(v):
    yield example(v, "cascade", {
        0:"Capital\nParis is populous.", 1:"Place\nBridge is old.",
        2:"Index\nParis is near Bridge.", 3:"Road\nParis is beautiful.",
        4:"Park\nBridge is green.", 5:"Paris\nParis and Bridge.",
        6:"Oak\nParis and Willow.", 7:"Nara\nParis Bridge Kyoto.",
        8:"Birch\nWillow and Lyon.", 9:"Grove\nLyon Cordoba.",
        10:"Index\nParis on Bridge.", 11:"Guide\nParis and Bridge."},
        {(1,0):"VALUE: Paris",(1,1):"VALUE: Bridge",(2,2):"VALUE: Paris",(2,3):"VALUE: Paris",
         (2,4):"VALUE: Paris",(2,5):"VALUE: Paris",(2,6):"VALUE: Willow",(2,7):"VALUE: Kyoto",
         (3,8):"VALUE: Lyon",(4,9):"VALUE: Cordoba",(2,10):"VALUE: Paris",(2,11):"VALUE: Paris"})
    yield example(v, "pair", {0:"City\nParis.",1:"City\nParis after 1990.",2:"City\nParis today."},
                  {(1,0):"VALUE: Paris",(1,1):"VALUE: Paris",(1,2):"VALUE: Paris"})
    yield example(v, "empty", {},{})
    yield example(v, "none", {0:"City\nParis."}, {(1,0):"VALUE: Paris"})
    rng=random.Random(870283)
    words=["Paris","Bridge","Kyoto","Lyon","Willow","Cordoba","Sigma","West","Delta","Swan","Oak"]
    for i in range(20):
        coverage=[rng.sample(words,4) for _ in range(16)]
        docs={j:"Title"+str(j%4)+"\n"+" ".join(lst)+"." for j,lst in enumerate(coverage)}
        actions={(w,j):rng.choice(["NONE","bad","VALUE: "+rng.choice(words)]+["VALUE: "+k for k in lst])
                 for w in range(1,5) for j,lst in enumerate(coverage)}
        yield example(v,"draw"+str(i),docs,actions)


def linked(v, replacement="Paris", self_link=False, answer="Paris"):
    docs = {0:"City\nParis.", 1:"City\nParis and Aspen.", 2:"River\nParis and Willow.",
            3:"Bird\nWillow and Lyon.", 4:"Hill\nLyon and Green."}
    actions = {(1,0):"VALUE: Paris", (1,1):"VALUE: "+replacement, (2,2):"VALUE: Willow",
               (3,3):"VALUE: Lyon", (4,4):"VALUE: Green"}
    if self_link:
        actions[2,1] = "VALUE: Aspen"
    identifier = "chain" + str(int(self_link)) + replacement + answer
    return example(v, identifier, docs, actions, answer)


def repeat(v, x, j):
    row, item, task = x
    row = deepcopy(row)
    row["episode"] += "."+str(j)
    for layer in row["waves"]:
        calls = [r["call"] for r in layer["readers"]] + layer["answerer_samples"]
        for c in calls:
            c["episode"] = row["episode"]
            c["seed"] = v.stable(v.SEED, c["episode"], c["action"])
    v.route(v.factual_calls(row), task[0], task[1], row["episode"], 0,
            v.hands_for(task[0]), row=row, prompts=v.PromptCheck(None))
    return row


def run(ns, v, arms):
    special = [linked(v), linked(v, self_link=True), linked(v, "paris"), linked(v, answer="yes"),
               example(v, "binary-no", {}, {}, "no")]
    samples = list(examples(v)) + special
    rows = [repeat(v, x, j) for x in samples for j in range(4)]
    items = {r["problem"]:i for r,i,_ in samples}
    tasks = {r["problem"]:q for r,_,q in samples}
    pristine = deepcopy(rows)
    tokenizer = SimpleNamespace(encode=lambda text,add_special_tokens:list(text.encode()))
    baseq, factual, edits, shared = ns["board_queries"](tokenizer, rows, items, include_empty_factual=True)
    paired, f, e, h, traces, extra = ns["paired_queries"](tokenizer, rows, items)
    assert f == factual and e.keys() == edits.keys() and shared == h
    assert len(paired) == len(baseq) + len(extra)
    assert all(x[0] >= len(baseq) for x in extra.values())
    for a, b in zip(baseq, paired[:len(baseq)], strict=True):
        assert a[0]["completion_ids"] == b[0]["completion_ids"]
    mapped = {r["episode"]:r for r in rows}
    for k, trace in traces.items():
        assert trace["r0"]["sha256"] == v.digest(paired[e[k][0]][0]["prompt_ids"])
        selection = extra.get(k, e[k])
        assert trace["rd"]["sha256"] == v.digest(paired[selection[0]][0]["prompt_ids"])
        assert (k in extra) == (len(trace["rd"]["removed"]) > 1)
        # Revalidate every retained post, including future accepted actions.
        # A restored duplicate must not introduce a fresh admission conflict.
        row = mapped[k[0]]
        q = tasks[row["problem"]][0]
        hands = v.hands_for(q)
        for branch, plan in (("r0",e[k]),("rd",selection)):
            if not trace[branch]["inserted"]:
                continue
            board = paired[plan[0]][0]["prompt_ids"]
            history = []
            for layer in row["waves"]:
                current = []
                for post in (p for p in board if p["wave"] == layer["wave"]):
                    reader = post["reader"]
                    call = next(a for a in layer["readers"] if a["reader"] == reader)
                    status, validated = v.card(call["call"]["text"], reader, hands[reader], q["evidence"],
                                               history, current)
                    assert status == "posted"
                    assert dict(validated, wave=layer["wave"], share=reader) == post
                    if branch == "rd" and layer["wave"] > 1:
                        assert any(c["wave"] == layer["wave"]-1 and c["reader"] != reader and
                                   c["value"] in call["triggers"] for c in history)
                    current.append(post)
                history.extend(current)
            assert history == board
    key = lambda n: (special[n][0]["episode"]+".0", 1, 0)
    assert traces[key(0)]["r0"]["inserted"] == [[1,1]]
    assert traces[key(0)]["cone"] == [0,1,2,3] and key(0) not in extra
    assert traces[key(1)]["rd"]["removed"] == [0,1]  # Self-trigger disallowed.
    assert traces[key(2)]["rd"]["removed"] == [0,1,2,3]  # "paris" differs from "Paris".
    cascade = traces["epoch-cascade.0",1,0]
    assert cascade["r0"]["removed"] == [0] and cascade["rd"]["removed"] == [0,2,4,5]
    assert cascade["rd"]["inserted"] == [[2,2],[2,11]]  # Same-wave substitute cannot restore a child.
    assert cascade["rd"]["checked"] == [[2,2,"posted"],[2,3,"trigger_lost"],[2,4,"sentence_not_located"],
                                        [2,5,"value_equals_key"],[2,10,"duplicate_pair"],[2,11,"posted"]]
    different = {k:SimpleNamespace(policy_input=i.policy_input, answers=["Seattle"]) for k,i in items.items()}
    blind = ns["paired_queries"](tokenizer, rows, different)
    assert traces == blind[4] and [x[0]["prompt_ids"] for x in paired] == [x[0]["prompt_ids"] for x in blind[0]]

    def fake_score(trainer, export, data, folder):
        queries[arm] = v.digest(data)
        logs = [[math.log(0.02 + (int(v.digest(query[0]["prompt_ids"])[:5], 16) % 100)/200)]
                for query in data]
        return dict(log_scores=logs,score_paths=["compiled_vllm"]*len(logs),gpu_seconds=0.,
            compiled_vllm_calls=[[{"prompt_suffix_log_likelihood":p[0]}] for p in logs],
            crosscheck=None, scorer_stack=dict(model_revision=v.REV,tokenizer_revision=v.REV,
                framework="vllm",vllm="0.30.0+cu129",dtype="bfloat16",seed=v.SEED,enable_lora=True,
                logprobs_mode="raw_logprobs", max_model_len=40960, max_num_seqs=64,
                max_num_batched_tokens=16384, enforce_eager=False, scheduler_verified=True,
                enable_prefix_caching=False,async_scheduling=False,batch_invariant=False,shrink_split_k=1,
                submission="pause_enqueue_resume",shrink_sha256="ecbd021b04df70a8eee89a3ba9a1f2088e497707e8c660d6f0af8f3966fc4218",
                batch_submission_sha256="1806e9a8469d2317fdd42c6cfe5a7af631a792385973fcc67a03532903b40876"))
    saved={}
    ns.update(score_board_queries=fake_score, partition=lambda rows,actions:([],[]),
              source=lambda path:dict(path=path.as_posix(),sha256="test"),
              write_json=lambda path,value:saved.update({path.name:value}),read=lambda p:saved[p.name])

    queries, all_weights, reports = {}, {}, {}
    for arm in arms:
        folder = Path(f"results/clean_train/{arm}-s1/update_1")
        rng = random.getstate()
        weights, credit = ns["prepare_credit"](arm, tokenizer, None, rows, items, None, folder,
                                                card_only=arm == "F-CS")
        assert rng == random.getstate() and rows == pristine
        doc = dict(seed_index=1, step=1, files={"scores.json":"test","advantages.json":"test"}, credit=credit)
        def verify(scores):
            return v.board_credit(arm, rows, tasks, scores, doc, v.PromptCheck(None))
        scored = json.loads(json.dumps(saved["scores.json"]))
        expected, report = verify(scored)
        actual = {(c["episode"],c["action"]):w for actions in weights.values() for c,w in actions}
        v.same(actual,expected,"action-level mismatch in "+arm)
        if arm in ("F-GS", "F-CS", "S") and not ns["BINARY"]:
            historical = ns["legacy"](arm, rows, items, scored)
            assert historical == weights
        if arm in ("R0","RD"):
            for field in ("inserted", "removed", "checked", "sha256"):
                changed = deepcopy(scored)
                changed["edits"][0]["trace"]["rd"][field] = "invalid"
                try:
                    verify(changed)
                except (ValueError, TypeError):
                    pass
                else:
                    raise AssertionError("unverified trace field "+field)
            changed = deepcopy(scored)
            next(x for x in changed["edits"] if x["correction"] is not None)["correction"][0] += .5
            try:
                verify(changed)
            except ValueError:
                pass
            else:
                raise AssertionError("modified correction accepted")
        if arm == "R0":
            for field, value in [("enforce_eager", True), ("max_num_batched_tokens", 8192),
                                 ("max_num_seqs", 32), ("scheduler_verified", False)]:
                changed = deepcopy(scored)
                changed["scoring"]["scorer_stack"][field] = value
                try:
                    verify(changed)
                except ValueError:
                    pass
                else:
                    raise AssertionError("accepted altered serving profile " + field)
        all_weights[arm], reports[arm] = actual, report
        assert (report["diagnostics"]["binary_questions"] == 2) == ns["BINARY"]
        empty = [x for (ep,action),x in actual.items() if ep=="epoch-binary-no.0" and action.endswith("answerer")]
        assert len(empty)==1 and (0 < empty[0] < 1 if ns["BINARY"] else empty[0] == 0)
    assert queries["R0"] == queries["RD"] and reports["R0"]["boards"] == len(paired)
    assert all_weights["R0"] != all_weights["RD"]
    assert queries["F-GS"] == queries["F-GP"]
    if "SHUFFLE" in arms:
        assert queries["MATCH"] == queries["S"] == queries["SHUFFLE"]
        assert set(x for (ep,a),x in all_weights["MATCH"].items() if ":reader:" in a) == {0., 1.}
        assert reports["SHUFFLE"]["diagnostics"]["changed_assignments"] > 0
        for arm in arms:
            baseline = {key:x for key,x in all_weights["S"].items() if key[1].endswith("answerer")}
            assert {key:x for key,x in all_weights[arm].items() if key in baseline} == baseline
    print(json.dumps(dict(arms=arms, binary=ns["BINARY"], rollouts=len(rows),
                          actions_per_arm=len(actual), edits=len(edits), corrections=len(extra),
                          complete_rescues=reports["RD"]["diagnostics"]["full_rescues"])))


def serving_test(mods):
    """Execute real request construction with a fake vLLM, including 97 boards and aliases."""
    engine = mods["code/swarm/engine.py"].decode()
    train = mods["code/swarm/clean_train.py"].decode()
    verify = mods["train/verify_train.py"].decode()
    alias = mods["code/swarm/alias_scoring.py"].decode()
    assert "training=True, max_num_seqs=64" in train
    assert "actual.model_config.enforce_eager" in engine and 'options["enforce_eager"]' not in engine
    assert "sched.max_num_seqs != 64" in engine and "sched.max_num_batched_tokens != 16384" in engine
    assert verify.count("scheduler_verified=True") == 2
    assert "eager_vllm" not in alias + verify and "enforce_eager" not in alias
    called = []
    boards = [[dict(prompt_ids=[i], completion_ids=[j]) for j in range(1 + i % 3)] for i in range(97)]
    def generate(reqs):
        called.append(reqs)
        return [dict(prompt_tokens=2, completion_tokens=1, cached_prompt_tokens=0, gpu_seconds=0.,
                     wall_seconds=0., prompt_suffix_log_likelihood=-i) for i in range(len(reqs))]
    engine = SimpleNamespace(stack={"max_num_seqs":64}, load_seconds=1., generate=generate,
                             close=lambda:called.append("closed"))
    def qualified(key, **options):
        assert options["max_num_seqs"] == 64 and options["prefix_cache"] is False
        assert options["logprobs_mode"] == "raw_logprobs" and not options.get("enforce_eager")
        return engine
    ns = dict(qualified_engine=qualified, TOKEN_FIELDS=("prompt_tokens","completion_tokens","cached_prompt_tokens"),
              Request=SimpleNamespace, read=lambda unused:boards, stable_seed=lambda *a:a[-1],
              write_json=lambda k,v:called.append(v))
    extract(alias, {"score_in_engine","worker","log_scores","summarize"}, ns)
    ns["worker"]("mock", None, None, None, None)
    assert len(called) == 3 and called[2] == "closed"
    assert [r.input_ids for r in called[0]] == [a["prompt_ids"]+a["completion_ids"] for b in boards for a in b]
    assert all(r.prompt_score_tokens == 1 for r in called[0])
    results = called[1]["calls"]
    assert [len(g) for g in results] == [len(g) for g in boards]
    assert [p for g in ns["log_scores"](results) for p in g] == [-i for i in range(len(called[0]))]
    assert ns["summarize"](results)["prompt_tokens"] == len(called[0])*2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--stratified", type=Path)
    args = parser.parse_args()
    require(__debug__, "unoptimized Python required")
    root = args.source
    if root:
        sw = root / "code/swarm"
        tr = root / "train"
        mu = root / "plan/clean"
        require(args.stratified, "use --stratified with --source")
        q = args.stratified
    else:
        sw = D.parents[4] / "acl_verified_20261224/private/runtime/code/swarm"
        tr = D.parents[4] / "clean_qa_20261221/train"
        mu = D.parents[2] / "ref"
        q = D.parents[1] / "qa36"
    originals = {k:consume((tr if k == "verify_train.py" or (not root and k == "clean_train.py") else sw)/k, h)
                 for k,h in ORIGINAL.items()}
    consume(q / "overlap.json", OVERLAP)
    for ds,arms,seeds in [("musique",NEW,3),("musique",NEW,5),("musique",FULL,3),
                          ("musique",FULL,5),("hotpot",CORE,3),("wiki",CORE,3)]:
        plan = mu if ds == "musique" else q/ds/"plan/clean" if root else q/ds
        mods = modify(ds,arms,originals,(plan/"split_audit.json").read_bytes(),seeds)
        serving_test(mods)
        ns, v = load_cpu(originals, mods)
        assert v.ARMS == arms and v.BINARY46 == ns["BINARY"] == (ds != "musique")
        assert f"expected_runs={len(arms)*seeds}," in mods["train/verify_train.py"].decode()
        assert f"choices={tuple(range(1,seeds+1))}" in mods["code/swarm/clean_train.py"].decode()
        if (ds, arms, seeds) in (("musique", FULL, 5), ("hotpot", CORE, 3)):
            run(ns, v, arms)
    print("PASS: CPU training credit, locked data manifests and independent verifier")


if __name__ == "__main__":
    main()
