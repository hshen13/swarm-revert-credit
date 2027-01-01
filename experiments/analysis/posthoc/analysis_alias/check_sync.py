"""CPU audit. Read only. Run from the training project. Print aggregate counts only.
python3 -B check_sync.py [--tokenizer SNAPSHOT_DIR]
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
            bool(duplicated), sum(probabilities[j] for j in sorted(duplicated)))

def tally(c, kind, pair):
    all_score, sync = pair
    require(math.isfinite(all_score) and 0 <= sync <= all_score, "invalid_score")
    c[kind] += 1
    c[kind+"_sync_gt1"] += int(sync>1)
    c[kind+"_sync_gt1_plus_1e_6"] += int(sync>1+1e-6)
    c[kind+"_max_sync"] = max(c[kind+"_max_sync"], sync)
    c[kind+"_ungated_gt1"] += int(all_score>1)
    c[kind+"_max_ungated"] = max(c[kind+"_max_ungated"], all_score)

def audit_update(folder, arm, seed, step, gold, token_groups, tokenized, c):
    global STAGE
    STAGE = "read_committed_update"
    summary = json.loads(raw(folder/"summary.json"))
    require((summary["arm"],summary["seed_index"],summary["step"])==(arm,seed,step), "arm_seed_step")
    def get(name):
        return json.loads(raw(folder/name, summary["files"][name]))
    rows = get("rollout.json")["rows"]
    scores = get("scores.json")
    weights = {(a["episode"],a["action"]):a["advantage"] for a in get("advantages.json")["outputs"]
               if a["action"].endswith(":answerer")}
    keys = list(gold)[16*(step-1):16*step]
    require([r["problem"] for r in rows]==[q for q in keys for _ in range(4)], "question_order")
    require(len(scores["factual"])==len(rows)==len({r["episode"] for r in rows})==64, "episodes")
    require(scores["scoring"]["scorer_stack"]["tokenizer_revision"]==REV, "tokenizer_revision")
    STAGE = "answerer_advantage"
    logs = scores["scoring"]["log_scores"]
    edits = scores["edits"]
    extra = iter((scores.get("repair_scoring") or {}).get("log_scores", []))
    require(len(logs)==len(rows)+len(edits), "score_count")
    edits_by_ep = collections.defaultdict(list)
    for edit in edits:
        edits_by_ep[edit["episode"]].append(edit)
    pos = 0
    for r in rows:
        ep, q = r["episode"], r["problem"]
        w = r["waves"][-1]
        board = w["board"]
        pair = scores["factual"][ep]
        tally(c,"factual",pair)
        s = pair[1]
        gs, pairs = token_groups[q]
        predicted = norm(r["answer"]) if r["answer"] is not None else None
        exact = predicted in {norm(a) for a in gold[q]}
        reward = exact and predicted in {norm(card["value"]) for card in board}
        require(exact == bool(r["em"]), "exact_match")
        action = w["answerer_samples"][0]["action"]
        advantage = weights[ep,action]
        require(math.isclose(advantage, float(reward)-s, rel_tol=1e-10, abs_tol=1e-10), "credit_mismatch")
        c["em_correct"] += int(exact)
        c["reward_one"] += int(reward)
        c["reward_one_negative_advantage"] += int(reward and advantage<0)
        c["em_correct_negative_advantage"] += int(exact and advantage<0)
        c["em_correct_offboard_negative_advantage"] += int(exact and not reward and advantage<0)
        c["em_correct_offboard"] += int(exact and not reward)
        c["factual_on_questions_with_prefix_overlap"] += int(tokenized and bool(pairs))
        all_p,sync_p,overlap,excess = selected(gs,pairs,board,logs[pos])
        require(math.isclose(pair[0],all_p,abs_tol=1e-10,rel_tol=1e-10) and
                math.isclose(s,sync_p,abs_tol=1e-10,rel_tol=1e-10),"factual_score_mismatch")
        c["factual_with_both_prefixes_on_board"] += int(overlap)
        c["max_overlap_excess"] = max(c["max_overlap_excess"],excess)
        pos += 1
        for edit in edits_by_ep.pop(ep, ()):
            pair = edit["scores"]
            tally(c,"edits",pair)
            primary_pair = edit.get("baseline_scores") or pair
            if edit.get("baseline_scores") is not None:
                tally(c,"extra_original_edits",primary_pair)
                require(math.isclose(pair[0],sum(math.exp(v) for v in next(extra)),abs_tol=1e-10,rel_tol=1e-10),
                        "substitution_alignment")
            require(math.isclose(primary_pair[0], sum(math.exp(v) for v in logs[pos]), abs_tol=1e-10,rel_tol=1e-10),
                    "edit_alignment")
            pos += 1
    require(not edits_by_ep and pos==len(logs) and next(extra,None) is None, "unmapped_edit")
    c["updates"] += 1

def run():
    global STAGE
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer")
    parser.add_argument("--no-tokenizer", action="store_true", help="Repeat the string-only audit")
    parser.add_argument("--train",type=Path,default=Path("results/clean_train"))
    parser.add_argument("--labels",type=Path,default=Path("plan/clean/train.labels.jsonl"))
    parser.add_argument("--arms",nargs="+",choices=["S","F-CS","F-GS","F-GP","F-RP"],default=["S","F-CS","F-GS"])
    parser.add_argument("--labels-only",action="store_true")
    args = parser.parse_args()
    STAGE = "train_labels"
    records = [json.loads(line) for line in raw(args.labels,LABELS).splitlines() if line.strip()]
    gold = {r["id"]:r["answers"] for r in records}
    require(len(gold)==len(records)==128 and hashlib.sha256("\n".join(gold).encode()).hexdigest()==ORDER, "training_ids")
    STAGE = "tokenization"
    encode,backend,revision = (None,"unavailable",False) if args.no_tokenizer else encoder(args.tokenizer)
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
            c = collections.Counter()
            for seed in range(1,4):
                for step in range(1,9):
                    audit_update(args.train/f"{arm}-s{seed}"/f"update_{step}",arm,seed,step,gold,t,bool(encode),c)
            if not encode:
                for k in ("factual_on_questions_with_prefix_overlap","factual_with_both_prefixes_on_board","max_overlap_excess"):
                    c[k] = None
            out["arms"][arm] = dict(c)
    print(json.dumps(out,allow_nan=False,sort_keys=True))

if __name__=="__main__":
    try:
        run()
    except Exception as exc:
        reason = str(exc) if isinstance(exc,RuntimeError) and str(exc).startswith("check:") else type(exc).__name__
        print(json.dumps(dict(status="failed",stage=STAGE,reason=reason)))
        sys.exit(1)
