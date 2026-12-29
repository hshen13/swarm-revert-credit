"""CPU audit. Read only. Run from the training project. Print aggregate counts only.
python3 -B decompose.py [--tokenizer SNAPSHOT_DIR]
Paired, frozen-data sensitivity only. No policy update or new rollout.
Raw .json or transparently compressed .json.gz records are accepted.
No data, weights, tokenizer, or code are downloaded. No training code is executed.
"""
import argparse, collections, gzip, hashlib, json, math, os, re, string, sys
from pathlib import Path

REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
ORDER = "921212c8d059671acf78cfa71b2c8830dff61dee8194d8eef2b3bafcef22c6a2"
LABELS = "d2dc33621e3da4952d4ad3944ac42c4358b964a8232292cd2af475f0fceeaba0"
STAGE = "start"

def require(ok, code):
    if not ok:
        raise RuntimeError("check:"+code)

def raw(p, expected=None):
    if p.is_file():
        b = p.read_bytes()
    else:
        with gzip.open(str(p)+".gz","rb") as f:
            b = f.read()
    require(expected is None or hashlib.sha256(b).hexdigest() == expected, "digest")
    return b

def norm(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())

def encoder(arg):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      CUDA_VISIBLE_DEVICES="", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", USE_TORCH="0", USE_TF="0", USE_FLAX="0")
    roots = [Path(os.getenv("HF_HOME", str(Path.home()/".cache/huggingface")))/"hub"]
    roots.extend(Path(os.environ[k]) for k in ("HF_HUB_CACHE","HUGGINGFACE_HUB_CACHE","TRANSFORMERS_CACHE") if k in os.environ)
    candidates = [Path(arg)] if arg else [p/"models--Qwen--Qwen3.5-9B"/"snapshots"/REV for p in roots]
    for p in candidates:
        if not (p/"tokenizer.json").is_file():
            continue
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(p), local_files_only=True, trust_remote_code=False)
            return lambda s: tuple(tok.encode(s, add_special_tokens=False)), "AutoTokenizer", p.name == REV
        except Exception:
            try:
                from tokenizers import Tokenizer
                tok = Tokenizer.from_file(str(p/"tokenizer.json"))
                return lambda s: tuple(tok.encode(s, add_special_tokens=False).ids), "tokenizers", p.name == REV
            except Exception:
                pass
    require(arg is None, "local_tokenizer_unavailable")
    return None, "unavailable", False

def groups(answers, encode):
    by = {}
    for a in answers:
        key = encode("ANSWER: "+a) if encode else a
        by.setdefault(key, set()).add(norm(a))
    shorter = [(i,j) for i,a in enumerate(by) for j,b in enumerate(by)
               if encode and len(a)<len(b) and b[:len(a)]==a]
    return list(by.values()), shorter

def selected(groups, pairs, board, vals):
    present = {norm(c["value"]) for c in board}
    on = [bool(g & present) for g in groups]
    require(len(on)==len(vals), "token_group_count")
    probabilities = [math.exp(v) for v in vals]
    eligible = {i for i,keep in enumerate(on) if keep}
    duplicated = {j for i,j in pairs if i in eligible and j in eligible}
    return (sum(probabilities), sum(p for i,p in enumerate(probabilities) if i in eligible),
            bool(duplicated), sum(p for i,p in enumerate(probabilities) if i in eligible and i not in duplicated))

def reconstruct(board, writes, root, cascade):
    gone, shared = {root}, []
    if cascade:
        for j in range(root+1,len(board)):
            card = board[j]
            triggers = writes[card["wave"],card["reader"]]["triggers"]
            parents = {i for i,c in enumerate(board[:j]) if c["wave"]+1==card["wave"]
                       and c["reader"]!=card["reader"] and c["value"] in triggers}
            if parents & gone:
                if parents-gone:
                    shared.append(j)
                else:
                    gone.add(j)
    return [c for i,c in enumerate(board) if i not in gone], shared

def diff(c, original, revised):
    c["n"] += 1
    c["changed"] += int(original!=revised)
    c["changed_gt1e_10"] += int(abs(original-revised)>1e-10)
    c["changed_gt1e_6"] += int(abs(original-revised)>1e-6)
    c["strict_sign_flip"] += int((original>0>revised) or (original<0<revised))
    c["strict_sign_flip_gt1e_10"] += int((original>1e-10 and revised < -1e-10) or
                                        (original < -1e-10 and revised>1e-10))
    c["to_zero"] += int(original!=0 and revised==0)
    c["from_zero"] += int(original==0 and revised!=0)
    c["nonzero_old"] += int(original!=0)
    c["nonzero_new"] += int(revised!=0)
    c["negative_old"] += int(original<0)
    c["negative_new"] += int(revised<0)
    c["l1_old"] += abs(original)
    c["l1_new"] += abs(revised)
    c["l1_delta"] += abs(original-revised)

def audit_update(folder, arm, seed, step, gold, token_groups, c):
    global STAGE
    STAGE = "read_committed_update"
    summary = json.loads(raw(folder/"summary.json"))
    require((summary["arm"],summary["seed_index"],summary["step"])==(arm,seed,step),"arm_seed_step")
    def get(name):
        return json.loads(raw(folder/name, summary["files"][name]))
    rows = get("rollout.json")["rows"]
    scores = get("scores.json")
    actions = get("advantages.json")["outputs"]
    weights = {(a["episode"],a["action"]):a["advantage"] for a in actions}
    require(len(actions)==len(weights), "duplicate_action")
    keys = list(gold)[16*(step-1):16*step]
    require([r["problem"] for r in rows]==[q for q in keys for _ in range(4)],"question_order")
    require(len(scores["factual"])==len(rows)==len({r["episode"] for r in rows})==64,"episodes")
    require(scores["scoring"]["scorer_stack"]["tokenizer_revision"]==REV,"tokenizer_revision")
    logs = scores["scoring"]["log_scores"]
    require(len(logs)==len(rows)+len(scores["edits"]),"score_count")
    edits = iter(scores["edits"])
    logged = iter(logs)
    facts, removed = {}, {}
    STAGE = "reconstruct_scores"
    mass={}
    def read_score(board, old, kind, key):
        vals = next(logged)
        ungated, orig, overlap, revised = selected(gs,pairs,board,vals)
        require(ungated==old[0] and orig==old[1], "saved_score_mismatch")
        a = c["boards"]
        a[kind+"_n"] += 1
        a[kind+"_with_overlap"] += int(overlap)
        a[kind+"_gt1_old"] += int(orig>1)
        a[kind+"_gt1_new"] += int(revised>1)
        a[kind+"_max_old"] = max(a[kind+"_max_old"],orig)
        a[kind+"_max_new"] = max(a[kind+"_max_new"],revised)
        values={norm(card["value"]) for card in board}
        mass[key]={i:math.exp(v) for i,v in enumerate(vals) if gs[i]&values}
        require(math.isclose(orig, sum(mass[key].values()), abs_tol=1e-12),"board_terms")
        return orig,revised
    for r in rows:
        ep, q = r["episode"], r["problem"]
        board = r["waves"][-1]["board"]
        gs,pairs = token_groups[q]
        facts[ep] = read_score(board,scores["factual"][ep],"factual",ep)
        if arm=="F-GS":
            continue
        writes = {(w["wave"],u["reader"]):u for w in r["waves"] for u in w["readers"]}
        for i, card in enumerate(board):
            key = ep,card["wave"],card["reader"]
            survivors, shared = reconstruct(board,writes,i,arm=="S")
            ed = next(edits)
            require((ed["episode"],ed["wave"],ed["reader"])==key and ed["shared_children"]==shared,"edit_key")
            removed[key] = read_score(survivors,ed["scores"],"edits",key)
            x,z=mass[ep],mass[key]
            assert z.keys()<=x.keys()
            lost=math.fsum(v for j,v in x.items() if j not in z)
            retained=math.fsum(x[j]-z[j] for j in z)
            total=facts[ep][0]-removed[key][0]
            assert abs(lost+retained-total)<1e-10
            mode='cascade' if len(survivors)<len(board)-1 else 'single'
            exactroot=any(norm(card['value']) in g for g in gs)
            for tag in ('full',mode,'exact' if exactroot else 'nonmatch', ('drop' if len(x)>len(z) else 'keep'), 'seed'+str(seed)):
                v=c['term_'+tag]
                v['n']+=1
                v['l1']+=abs(total)
                v['lost']+=lost
                v['retained_abs']+=abs(retained)
                v['retained_signed']+=retained
                v['nonzero']+=int(total!=0)
                v['lost_nonzero']+=int(lost!=0)
                v['other_nonzero']+=int(retained!=0)
                v['mixed']+=int(lost!=0 and retained!=0)
                v['cancellation']+=abs(retained)+lost-abs(total)
    require(next(edits,None) is None and next(logged,None) is None,"unmapped_edit")
    STAGE = "reconstruct_advantages"
    def recorded(ep, call, expected):
        a = weights.pop((ep,call["action"]))
        require(math.isclose(a,expected,rel_tol=1e-10,abs_tol=1e-10),"saved_advantage_mismatch")
        c["verified"]["actions"] += 1
        c["verified"]["max_error"] = max(c["verified"]["max_error"],abs(a-expected))
    for r in rows:
        ep,q = r["episode"],r["problem"]
        original,revised = facts[ep]
        board = r["waves"][-1]["board"]
        cards = {(x["wave"],x["reader"]):norm(x["value"]) for x in board}
        aliases = {norm(a) for a in gold[q]}
        predicted = norm(r["answer"]) if r["answer"] is not None else None
        exact = predicted in aliases
        require(exact==bool(r["em"]), "exact_match")
        reward = float(exact and predicted in cards.values())
        old_ans,new_ans = reward-original, reward-revised
        if arm=="F-GS":
            others = [facts[p["episode"]] for p in rows if p["problem"]==q and p["episode"]!=ep]
            require(len(others)==3,"group_size")
            group_old = original-math.fsum(a for a,b in others)/3
            group_new = revised-math.fsum(b for a,b in others)/3
        for w in r["waves"]:
            for call in w.get("answerer_samples",()):
                recorded(ep,call,old_ans if w is r["waves"][-1] else 0.)
            for u in w["readers"]:
                key = w["wave"],u["reader"]
                posted = bool(u["posted"])
                require(posted==(key in cards),"accepted_card")
                if arm=="F-GS":
                    a,b = group_old,group_new
                elif posted:
                    x,y = removed.pop((ep,*key))
                    a,b = original-x,revised-y
                else:
                    a,b = 0.,0.
                recorded(ep,u["call"],a)
                diff(c["all_readers"],a,b)
                if posted:
                    diff(c["accepted"],a,b)
                    diff(c["alias" if cards[key] in aliases else "other"],a,b)
        diff(c["answerers"],old_ans,new_ans)
        if exact:
            diff(c["correct"],old_ans,new_ans)
            diff(c["on_board_correct" if reward else "off_board_correct"],old_ans,new_ans)
    require(not removed and not weights,"unmapped_advantage")
    c["verified"]["updates"] += 1

def totals(c):
    for label in ["alias","other"]:
        for attr in ["l1_old","l1_new"]:
            den = c["accepted"][attr]
            c[label][attr+"_share_of_accepted"] = c[label][attr]/den if den else None
    return {k:dict(v) for k,v in c.items()}

def run():
    global STAGE
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer")
    parser.add_argument("--train",type=Path,default=Path("results/clean_train"))
    parser.add_argument("--labels",type=Path,default=Path("plan/clean/train.labels.jsonl"))
    parser.add_argument("--arms",nargs="+",choices=["S","F-CS","F-GS"],default=["S","F-CS","F-GS"])
    parser.add_argument("--labels-only",action="store_true")
    args = parser.parse_args()
    STAGE = "train_labels"
    records = [json.loads(line) for line in raw(args.labels,LABELS).splitlines() if line.strip()]
    gold = {r["id"]:r["answers"] for r in records}
    require(len(gold)==len(records)==128 and hashlib.sha256("\n".join(gold).encode()).hexdigest()==ORDER, "training_ids")
    STAGE = "tokenization"
    encode,backend,revision = encoder(args.tokenizer)
    require(encode is not None,"supply_local_tokenizer")
    t = {q:groups(a,encode) for q,a in gold.items()}
    count = sum(bool(pairs) for _,pairs in t.values())
    out = dict(training_items=len(gold), raw_aliases=sum(map(len,gold.values())), labels_and_order_verified=True,
               tokenizer_backend=backend,snapshot_directory_is_pinned_revision=revision,
               distinct_token_sequences=sum(len(g) for g,_ in t.values()) if encode else None,
               items_with_prefix_overlap=count if encode else None,
               proper_prefix_pairs=sum(len(p) for _,p in t.values()) if encode else None,
               prefix_pairs_with_equal_normalized_forms=sum(bool(g[i]&g[j]) for g,p in t.values() for i,j in p) if encode else None)
    if not args.labels_only:
        out["arms"] = {}
        for arm in args.arms:
            c = collections.defaultdict(collections.Counter)
            for seed in range(1,4):
                for step in range(1,9):
                    audit_update(args.train/f"{arm}-s{seed}"/f"update_{step}",arm,seed,step,gold,t,c)
            out["arms"][arm] = totals(c)
    print(json.dumps(out,allow_nan=False,sort_keys=True))

if __name__=="__main__":
    try:
        run()
    except Exception as exc:
        reason = str(exc) if isinstance(exc,RuntimeError) and str(exc).startswith("check:") else type(exc).__name__
        print(json.dumps(dict(status="failed",stage=STAGE,reason=reason)))
        sys.exit(1)
