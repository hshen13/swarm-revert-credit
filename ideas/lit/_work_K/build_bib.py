"""Build paper_swarm/references.bib and paper_swarm/BIB_LEDGER.md from records fetched in this session.
Titles, authors and years are read from the saved records (arXiv API jsonl, venue1/venue2 jsonl from
OpenReview and Crossref, USENIX pages); nothing is typed from memory except the per-entry venue choice
and the 'used for' phrase."""
import json, glob, re, sys, unicodedata, os
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "paper_swarm"))
TODAY = "2026-11-26"

# ---------- load records ----------
ARX = {}
for fn in glob.glob(os.path.join(HERE, "*.jsonl")):
    b = os.path.basename(fn)
    if b.startswith("venue") or b.startswith("crossref"):
        continue
    for l in open(fn, encoding="utf-8"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if "id" in r and "authors" in r:
            ARX[r["id"]] = r
VEN = {}
for fn in ("venue1.jsonl", "venue2.jsonl", "venue3.jsonl", "venue4.jsonl"):
    p = os.path.join(HERE, fn)
    if not os.path.exists(p):
        continue
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        VEN.setdefault(r["key"], []).extend(x for x in r["found"] if "error" not in x)


def usenix(fn):
    t = open(os.path.join(HERE, fn), encoding="utf-8", errors="replace").read()
    g = lambda k: re.findall(r'citation_%s" content="([^"]*)"' % k, t)
    return {"title": g("title")[0].replace("{", "").replace("}", ""), "authors": g("author"),
            "booktitle": g("conference_title")[0], "year": g("publication_date")[0][:4],
            "pages": g("firstpage")[0] + "--" + g("lastpage")[0]}


def orec(aid, venue):
    """OpenReview record with this venue label."""
    for r in VEN.get(aid, []):
        if r.get("src") == "openreview" and r.get("venue") == venue and r.get("sim", 0) >= 0.9:
            au = [a["fullname"] if isinstance(a, dict) else a for a in r["authors"]]
            return {"title": r["title"], "authors": au, "forum": r["forum"]}
    raise SystemExit("no OpenReview record %s %s" % (aid, venue))


def crec(aid, doi):
    for r in VEN.get(aid, []):
        if r.get("src") == "crossref" and (r.get("doi") or "").lower() == doi.lower():
            return r
    raise SystemExit("no Crossref record %s %s" % (aid, doi))


# ---------- LaTeX helpers ----------
ACC = {"́": "'", "̀": "`", "̈": '"', "̂": "^", "̃": "~", "̌": "v", "̧": "c", "̊": "r", "̄": "=", "̆": "u", "̇": ".", "̨": "k", "̋": "H"}
SPEC = {"ø": "{\\o}", "Ø": "{\\O}", "ł": "{\\l}", "Ł": "{\\L}", "ß": "{\\ss}", "ı": "{\\i}", "æ": "{\\ae}", "Æ": "{\\AE}", "đ": "{\\dj}", "’": "'", "‘": "`", "“": "``", "”": "''", "–": "--", "—": "---", "♫": ""}
UNMAPPED = set()


def tex(s):
    out = []
    for ch in s:
        if ord(ch) < 128:
            out.append(ch); continue
        if ch in SPEC:
            out.append(SPEC[ch]); continue
        d = unicodedata.normalize("NFD", ch)
        if len(d) == 2 and d[1] in ACC and ord(d[0]) < 128:
            base = d[0]
            out.append("{\\%s{%s}}" % (ACC[d[1]], base))
        else:
            UNMAPPED.add(ch); out.append(ch)
    s = "".join(out)
    s = re.sub(r"(?<!\\)&", r"\\&", s)
    s = re.sub(r"(?<!\\)%", r"\\%", s)
    s = re.sub(r"(?<!\\)#", r"\\#", s)
    return " ".join(s.split())


def authors_field(names):
    first = " ".join(names[0].split()) if names else ""
    if first.lower() in ("kimi team", "gemma team") and len(names) > 100:
        return "{" + first + "}"
    fixed = []
    for n in names:
        n = " ".join(n.split())
        if n.lower() in ("kimi team", "gemma team", "qwen team", "deepseek-ai"):
            fixed.append("{" + n + "}")
        else:
            fixed.append(tex(n))
    return " and ".join(fixed)


def key_for(aid):
    return "arx" + aid.replace(".", "")


# ---------- the list ----------
# (arxiv id or None, used for, venue spec or None)
# venue spec: dict(kind, src, ...) resolved below
E = []


def add(aid, use, **v):
    E.append((aid, use, v))


G = "Advances in Neural Information Processing Systems"
# multi-agent systems; debate vs voting
add("2305.14325", "multi-agent debate (structure I2)", kind="or", venue="ICML 2024 Poster", booktitle="International Conference on Machine Learning (ICML)", year="2024")
add("2308.08155", "multi-agent conversation framework", kind="or", venue="COLM", booktitle="First Conference on Language Modeling (COLM)", year="2024")
add("2203.11171", "sampling plus voting baseline (I1)", kind="or", venue="ICLR 2023 poster", booktitle="International Conference on Learning Representations (ICLR)", year="2023")
add("2508.17536", "debate vs voting, theory and evidence", kind="cr", doi="10.52202/085713-3405")
add("2609.35875", "budget-matched debate vs voting on small models")
add("2507.01701", "blackboard-style LLM multi-agent system")
add("2610.16120", "shared-datastore coordination at scale")
add("2604.02460", "single agent vs multi-agent at equal thinking-token budget (cited in related.tex)")
add("2605.01566", "debate vs self-consistency at equal compute (cited in related.tex)", kind="cr", doi="10.18653/v1/2026.acl-srw.1")
add("2610.04686", "conditions under which debate helps (cited in related.tex)", kind="or", venue="NeurIPS 2026 poster", booktitle=G + " (NeurIPS)", year="2026")
# swarm RL and credit assignment
add("2602.02276", "Agent Swarm / PARL, orchestrator-only RL (R3)")
add("2601.23228", "per-action judge reward for all agents (R4)")
add("2602.08335", "leave-one-out Shapley credit (R5)")
add("2502.18439", "verifier score plus influence reward (R6)", kind="cr", doi="10.18653/v1/2025.acl-long.1459")
add("2510.04678", "planner and worker trained in one model")
add("2504.16129", "multi-agent reinforcement fine-tuning framework", kind="or", venue="DAI 2026 Oral", booktitle="Distributed Artificial Intelligence (DAI)", year="2026")
add("2611.32539", "shared-policy organization trained from one collective advantage (R2)")
add("2603.06859", "counterfactual continuation credit from the shared prefix")
add("2604.17693", "critic-free counterfactual credit for sequential teams", kind="or", venue="NeurIPS 2026 poster", booktitle=G + " (NeurIPS)", year="2026")
add("2603.21563", "agent-removal counterfactual credit")
add("2510.11062", "agent- and turn-wise GRPO groups", kind="or", venue="ICLR 2026 Poster", booktitle="International Conference on Learning Representations (ICLR)", year="2026")
add("2602.08847", "per-agent advantage normalization", kind="or", venue="NeurIPS 2026 poster", booktitle=G + " (NeurIPS)", year="2026")
add("2508.04652", "trajectory-level multi-agent GRPO")
add("2605.24202", "single-agent RL vs multi-agent RL workflows")
add("2611.17041", "rubric-gated credit in shared-policy swarm RL")
add("2611.06956", "serving and RL co-designed around shared KV prefixes")
add("2410.08146", "process reward fitted to rollout-measured step advantage", kind="or", venue="ICLR 2025 Spotlight", booktitle="International Conference on Learning Representations (ICLR)", year="2025")
add("1705.08926", "counterfactual baseline in multi-agent policy gradients", kind="cr", doi="10.1609/aaai.v32i1.11794")
add(None, "difference rewards", kind="wolpert")
add("2509.21240", "prefix-sharing tree rollouts, intra-tree groups", kind="or", venue="ICLR 2026 Poster", booktitle="International Conference on Learning Representations (ICLR)", year="2026")
add("2605.27621", "judge attribution vs agent ablation")
add("2607.18255", "single-trajectory semantic Shapley attribution")
add("2608.14375", "value of a message measured by removal and replay")
add("2606.05263", "predicted credit corrected by a replayed random subset")
add("2610.17893", "information-based per-message reward")
# rubric and judge rewards
add("2507.17746", "rubric scores as RL reward", kind="or", venue="ICLR 2026 Poster", booktitle="International Conference on Learning Representations (ICLR)", year="2026")
add("2610.26932", "expert rubrics as dense reward")
add("2606.04923", "reward hacking in rubric RL, controlled testbed")
add("2608.11669", "rubric dropout against reward hacking")
add("2606.21262", "per-step rubric rewards co-evolving with the agent")
add("2607.01830", "multi-role rubric generation for judging and reward")
add("2605.12474", "reward hacking in rubric RL, verifier failure vs rubric design", kind="or", venue="NeurIPS 2026 poster", booktitle=G + " (NeurIPS)", year="2026")
add("2306.05685", "LLM-as-a-judge", kind="cr", doi="10.52202/075280-2020")
# serving speed and cache sharing
add("2309.06180", "vLLM serving engine", kind="cr", doi="10.1145/3600006.3613165")
add("2312.07104", "SGLang, radix-tree prefix cache", kind="cr", doi="10.52202/079017-2000")
add("2402.05099", "batched attention over a shared prefix (E5)")
add("2405.19888", "application-level serving of LLM programs", kind="usenix", file="usenix_parrot.html")
add("2502.13965", "program-level scheduling for agents", kind="usenix", file="usenix_luo.html")
add("2510.12872", "KV reuse across agent contexts", kind="cr", doi="10.52202/085713-0605")
add("2411.02820", "KV sharing across fine-tuned models", kind="usenix", file="usenix_droidspeak.html")
add("2604.03143", "round-level KV sharing for synchronized agents")
add("2611.08638", "prompt reordering for prefix reuse")
add("2604.06370", "copy-on-write KV cache for multi-LoRA agents (cited in related.tex)")
add("2510.03215", "KV-cache messages between models (cited in related.tex)", kind="or", venue="ICLR 2026 Poster", booktitle="International Conference on Learning Representations (ICLR)", year="2026")
add("2511.20639", "latent collaboration between agents (cited in related.tex)", kind="or", venue="ICML 2026 spotlight", booktitle="International Conference on Machine Learning (ICML)", year="2026")
add("2610.23056", "one-shot latent messages (cited in related.tex)")
add("2611.27119", "training and rollout co-resident on one GPU (cited in related.tex)")
add("2503.08311", "memory-bound batched decoding (throughput bound)", kind="cr", doi="10.1109/cloud67622.2025.00036")
# RL basics
add("2402.03300", "GRPO")
add("1707.06347", "PPO")
add("2106.09685", "LoRA", kind="or", venue="ICLR 2022 Poster", booktitle="International Conference on Learning Representations (ICLR)", year="2022")
# benchmarks
add("2108.00573", "MuSiQue (task T1)", kind="cr", doi="10.1162/tacl_a_00475")
add("1809.09600", "HotpotQA (task T1)", kind="cr", doi="10.18653/v1/d18-1259")
add("2103.03874", "MATH (task T2)", kind="math")
add("2505.11556", "HiddenBench (task T3)", kind="or", venue="ICML 2026 regular", booktitle="International Conference on Machine Learning (ICML)", year="2026")
add("2507.08616", "AgentsNet coordination benchmark")
# base models
add("2505.09388", "Qwen3 family report (nearest citable report for Qwen3.5 / Qwen3.8)")
add("2607.02770", "Gemma 4 base models")

EXTRA = {}  # filled from venue2 results by hand after reading them (arxiv id -> add kwargs)
if os.path.exists(os.path.join(HERE, "venue_overrides.json")):
    EXTRA = json.load(open(os.path.join(HERE, "venue_overrides.json"), encoding="utf-8"))

bib, led = [], []
DIFF = []
for aid, use, v in E:
    if aid in EXTRA:
        v = dict(v, **EXTRA[aid])
    kind = v.get("kind")
    a = ARX.get(aid) if aid else None
    if aid and a is None:
        raise SystemExit("missing arXiv record " + aid)
    key = key_for(aid) if aid else None
    f = []  # (field, value)
    if kind is None:
        typ = "article"
        f += [("title", "{" + tex(a["title"]) + "}"), ("author", authors_field(a["authors"])),
              ("journal", "arXiv preprint arXiv:" + aid), ("year", a["published"][:4]),
              ("eprint", aid), ("archivePrefix", "arXiv"), ("primaryClass", a["cat"])]
        if v.get("note"):
            f.append(("note", v["note"]))
        src = "arXiv API id_list (v1 %s)" % a["published"]
        if v.get("ledger"):
            src += "; " + v["ledger"]
        idd = "arXiv:" + aid
    elif kind == "or":
        o = orec(aid, v["venue"])
        typ = "inproceedings"
        nz = lambda L: [re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", x).lower()) for x in L]
        same_people = nz(o["authors"]) == nz(a["authors"])
        if same_people:
            o["authors"] = a["authors"]  # identical names; arXiv record has the cleaner spelling/case
        else:
            DIFF.append((aid, o["authors"], a["authors"]))
        if nz([o["title"]]) != nz([a["title"]]):
            DIFF.append((aid, o["title"], a["title"]))
        f += [("title", "{" + tex(o["title"]) + "}"), ("author", authors_field(o["authors"])),
              ("booktitle", v["booktitle"]), ("year", v["year"]),
              ("url", "https://openreview.net/forum?id=" + o["forum"]), ("eprint", aid), ("archivePrefix", "arXiv"),
              ("note", "arXiv:" + aid)]
        src = "OpenReview API record '%s' (forum %s); arXiv API" % (v["venue"], o["forum"])
        idd = "arXiv:" + aid
    elif kind == "cr":
        c = crec(aid, v["doi"])
        jour = c["venue"]
        title = c["title"].replace("♫", "").strip()
        if "Transactions of the Association" in jour or jour == "Advances in Complex Systems":
            typ = "article"
            f += [("title", "{" + tex(title) + "}"), ("author", authors_field(c["authors"])), ("journal", jour),
                  ("volume", str(c.get("volume") or "")), ("pages", (c.get("pages") or "").replace("-", "--")), ("year", c["year"])]
        else:
            typ = "inproceedings"
            bt = jour
            if bt.startswith("Advances in Neural Information Processing Systems"):
                bt = "Advances in Neural Information Processing Systems (NeurIPS)"
                vol = jour.split()[-1]
                f += [("title", "{" + tex(title) + "}"), ("author", authors_field(c["authors"])), ("booktitle", bt), ("volume", vol)]
            else:
                f += [("title", "{" + tex(title) + "}"), ("author", authors_field(c["authors"])), ("booktitle", bt)]
            if c.get("pages"):
                f.append(("pages", c["pages"].replace("-", "--")))
            f.append(("year", c["year"]))
        f += [("doi", c["doi"]), ("eprint", aid), ("archivePrefix", "arXiv"), ("note", "arXiv:" + aid)]
        f = [(k, x) for k, x in f if x]
        src = "Crossref DOI record; arXiv API"
        nz = lambda L: [re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", x).lower()) for x in L]
        if nz(c["authors"]) != nz(a["authors"]):
            DIFF.append((aid, c["authors"], a["authors"]))
        if nz([title]) != nz([a["title"]]):
            DIFF.append((aid, title, a["title"]))
        idd = "doi:%s; arXiv:%s" % (c["doi"], aid)
    elif kind == "usenix":
        u = usenix(v["file"])
        typ = "inproceedings"
        note = "arXiv:" + aid
        if re.sub(r"\W", "", u["title"].lower()) != re.sub(r"\W", "", a["title"].lower()):
            note += " (preprint title: " + tex(a["title"]) + ")"
        f += [("title", "{" + tex(u["title"]) + "}"), ("author", authors_field(u["authors"])), ("booktitle", u["booktitle"]),
              ("pages", u["pages"]), ("year", u["year"]), ("eprint", aid), ("archivePrefix", "arXiv"), ("note", note)]
        src = "USENIX presentation page (citation meta tags); arXiv API"
        nz = lambda L: [re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", x).lower()) for x in L]
        if nz(u["authors"]) != nz(a["authors"]):
            DIFF.append((aid, u["authors"], a["authors"]))
        if nz([u["title"]]) != nz([a["title"]]):
            DIFF.append((aid, u["title"], a["title"]))
        idd = "arXiv:" + aid
    elif kind == "wolpert":
        w = None
        for l in open(os.path.join(HERE, "crossref_manual.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            if (r.get("doi") or "").lower() == "10.1142/s0219525901000188":
                w = r
        typ, key = "article", "wolpert2001optimal"
        title = w["title"].title().replace(" For ", " for ").replace(" Of ", " of ")
        au = [" ".join(p if len(p) <= 2 else p.capitalize() for p in n.split()) for n in w["authors"]]
        f += [("title", "{" + title + "}"), ("author", " and ".join(au)), ("journal", w["venue"]), ("volume", str(int(w["volume"]))),
              ("number", "2--3"), ("pages", w["page"].replace("-", "--")), ("year", str(w["year"])), ("doi", w["doi"])]
        src = "Crossref title query (record is upper-case; case normalized, issue '02n03' written as 2--3)"
        idd = "doi:" + w["doi"]
    elif kind == "math":
        m = v.get("rec")
        if m:
            typ = "inproceedings"
            f += [("title", "{" + tex(m["title"]) + "}"), ("author", authors_field(m["authors"])), ("booktitle", m["booktitle"]),
                  ("year", m["year"]), ("url", m["url"]), ("eprint", aid), ("archivePrefix", "arXiv"), ("note", "arXiv:" + aid)]
            src = m["src"] + "; arXiv API"
        else:
            typ = "article"
            f += [("title", "{" + tex(a["title"]) + "}"), ("author", authors_field(a["authors"])),
                  ("journal", "arXiv preprint arXiv:" + aid), ("year", a["published"][:4]), ("eprint", aid), ("archivePrefix", "arXiv"),
                  ("note", "arXiv comment: " + (a.get("comment") or "")[:40])]
            src = "arXiv API id_list; venue not confirmed on a proceedings page"
        idd = "arXiv:" + aid
    else:
        raise SystemExit("bad kind " + str(kind))
    body = ",\n".join("  %s = {%s}" % (k, x) for k, x in f)
    bib.append("@%s{%s,\n%s\n}\n" % (typ, key, body))
    led.append("| `%s` | %s | %s | %s | %s |" % (key, idd, src, TODAY, use))

os.makedirs(OUT, exist_ok=True)
head = "% references.bib for the swarm RL + rubric paper. Built by lit/_work_K/build_bib.py on " + TODAY + ".\n" \
       "% Every entry was checked against a primary record fetched that day; see BIB_LEDGER.md.\n\n"
open(os.path.join(OUT, "references.bib"), "w", encoding="utf-8", newline="\n").write(head + "\n".join(bib))
json.dump(led, open(os.path.join(HERE, "ledger_rows.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("entries:", len(bib), "unmapped chars:", UNMAPPED)
for d in DIFF:
    print("DIFF", d)
