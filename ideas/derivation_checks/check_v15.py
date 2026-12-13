# -*- coding: utf-8 -*-
"""Numerical checks for chapter ch26 (why the swarm does not pull away from one agent).  Sections continue check_v14.py.

Input: server_analysis/gap_anchors.json, produced by server_analysis/gap_anchors.py from the corrected amendment-12
restart of qwen35_9b (dev items 51-100), the untrained K=16 records and the default one-agent reference.
Rows marked 'arithmetic' combine measured constants and are not measurements.
Run: python check_v15.py
"""
import json
import statistics as st
from collections import Counter
from pathlib import Path

D = json.loads((Path(__file__).parent / "server_analysis" / "gap_anchors.json").read_text())
S, A1, C = D["single"], D["onea4"], D["cells"]
K = 16
OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print(f"   [{'pass' if cond else 'FAIL'}] {name}")


def frac(a, b):
    return a / b if b else float("nan")


def ledger(rows):
    v = list(rows.values())
    L = [x for x in v if x["last"]]
    nL = [x for x in v if not x["last"]]
    return {"n": len(v), "em": sum(x["em"] for x in v), "L": len(L), "emL": sum(x["em"] for x in L),
            "emnL": sum(x["em"] for x in nL), "lastw1": sum(x["lastw1"] for x in v), "chain": sum(x["chain"] for x in v),
            "cards": st.mean(x["cards"] for x in v), "hopcards": st.mean(x["hopcards"] for x in v)}


# ------------------------------------------------------------------------------------------------------------------
print("S36  accuracy ledger: EM = P(L) q_L + (1 - P(L)) q_notL on the same 50 development items")
single_em = sum(x["em"] for x in S.values())
onea_em = sum(x["em"] for x in A1.values())
print(f"   one agent, default: EM {single_em:.0f}/50;  one-agent RL (1A) after 4 updates: {onea_em:.0f}/50")
LED = {}
for name in ("U0", "GT4", "O2", "O4"):
    g = ledger(C[name]); LED[name] = g
    pL, qL, qn = g["L"] / 50, frac(g["emL"], g["L"]), frac(g["emnL"], 50 - g["L"])
    g.update(pL=pL, qL=qL, qn=qn)
    print(f"   {name:4s}: EM {g['em']:.0f}/50 = {g['em']/50:.3f};  P(L) {g['L']}/50 = {pL:.2f};  q_L {g['emL']:.0f}/{g['L']} = {qL:.3f};"
          f"  q_notL {g['emnL']:.0f}/{50-g['L']} = {qn:.3f};  last hop in wave 1 {g['lastw1']};  whole chain {g['chain']};"
          f"  cards on board {g['cards']:.1f}, of which hop facts {g['hopcards']:.2f}")
    check(f"{name}: P(L) q_L + (1-P(L)) q_notL reproduces EM", abs(pL * qL + (1 - pL) * qn - g["em"] / 50) < 1e-9)
o4 = LED["O4"]
print(f"   O4 split: no last hop {50-o4['L']} items EM {o4['emnL']:.0f};"
      f" last hop without whole chain {o4['L']-o4['chain']} items EM {sum(x['em'] for x in C['O4'].values() if x['last'] and not x['chain']):.0f};"
      f" whole chain {o4['chain']} items EM {sum(x['em'] for x in C['O4'].values() if x['chain']):.0f}")
pair = Counter((int(S[p]["em"]), int(C["O4"][p]["em"])) for p in S)
cat = Counter(("L" if C["O4"][p]["last"] else "noL") for p in S if S[p]["em"] and not C["O4"][p]["em"])
print(f"   paired with one agent (one agent, swarm): {dict(pair)};  one agent right and swarm wrong: {dict(cat)}")

# ------------------------------------------------------------------------------------------------------------------
print("S37  wave 1: posting is barely selective, and the last-hop reader picks the right span about half the time")
SIG = {}
for name in ("U0", "GT4", "O2", "O4"):
    v = list(C[name].values())
    posts = sum(x["waves"][0]["checks"].get("posted", 0) for x in v)
    nones = sum(x["waves"][0]["checks"].get("none", 0) for x in v)
    kinds = Counter(x["last_reader"]["kind"] for x in v)
    lr_posted = kinds["right"] + kinds["other_span_same_paragraph"] + kinds["other_paragraph_in_share"]
    sigma = frac(kinds["right"], lr_posted)
    sel = frac(lr_posted / 50, posts / (50 * K))
    SIG[name] = dict(sigma=sigma, posts=posts, hits=kinds["right"], lr_posted=lr_posted, sel=sel, kinds=kinds)
    print(f"   {name:4s}: wave-1 posts {posts/50:.1f} per task (of {K} readers), NONE {nones/50:.1f};"
          f"  last-hop reader posted {lr_posted}/50, of which right span {kinds['right']} -> sigma {sigma:.2f};"
          f"  selectivity P(post|last reader)/P(post|any reader) {sel:.2f};"
          f"  hits per post {kinds['right']/posts:.3f} vs sigma*sel/K {sigma*sel/K:.3f}")
    print(f"         last-hop reader in wave 1: {dict(kinds)}")
    check(f"{name}: hits per post equals sigma * selectivity / K", abs(kinds["right"] / posts - sigma * sel / K) < 1e-9)
print(f"   from U0 to O4: posts x{SIG['O4']['posts']/SIG['U0']['posts']:.2f}, wave-1 last-hop hits x{SIG['O4']['hits']/SIG['U0']['hits']:.2f},"
      f" hits per post {SIG['U0']['hits']/SIG['U0']['posts']:.3f} -> {SIG['O4']['hits']/SIG['O4']['posts']:.3f}")
for name in ("U0", "O4"):
    g, s = LED[name], SIG[name]
    ceil = s["sigma"] * g["qL"] + (1 - s["sigma"]) * g["qn"]
    print(f"   {name}: wave-1 structure ceiling sigma q_L + (1 - sigma) q_notL = {ceil:.3f} ({ceil*50:.1f}/50); measured EM {g['em']/50:.3f}")
check("O4 EM is within 1/50 of the wave-1 ceiling at its own sigma, q_L, q_notL",
      abs(SIG["O4"]["sigma"] * LED["O4"]["qL"] + (1 - SIG["O4"]["sigma"]) * LED["O4"]["qn"] - LED["O4"]["em"] / 50) <= 0.02 + 1e-9)

# ------------------------------------------------------------------------------------------------------------------
print("S38  why updates 2 -> 4 did not move EM: dEM = dP(L)(q_L - q_notL) + P(L) dq_L + (1 - P(L)) dq_notL")
a, b = LED["O2"], LED["O4"]
t1 = (b["pL"] - a["pL"]) * (a["qL"] - a["qn"])
t2 = b["pL"] * (b["qL"] - a["qL"])
t3 = (1 - b["pL"]) * (b["qn"] - a["qn"])
print(f"   O2 -> O4: P(L) {a['pL']:.2f} -> {b['pL']:.2f}, q_L {a['qL']:.3f} -> {b['qL']:.3f}, q_notL {a['qn']:.3f} -> {b['qn']:.3f}, cards {a['cards']:.1f} -> {b['cards']:.1f}")
print(f"   terms: more last hops {t1:+.3f}, q_L {t2:+.3f}, q_notL {t3:+.3f}; sum {t1+t2+t3:+.3f}; measured dEM {(b['em']-a['em'])/50:+.3f}")
check("the three terms sum to the measured change", abs(t1 + t2 + t3 - (b["em"] - a["em"]) / 50) < 1e-9)

# ------------------------------------------------------------------------------------------------------------------
print("S39  by number of hops: one agent decays with hops, the swarm does not")
for h in (2, 3, 4):
    ps = [p for p in S if S[p]["hops"] == h]
    print(f"   {h} hops: n {len(ps)};  one agent {sum(S[p]['em'] for p in ps):.0f};  1A {sum(A1[p]['em'] for p in ps):.0f};"
          f"  swarm O4 {sum(C['O4'][p]['em'] for p in ps):.0f};  O4 P(L) {sum(C['O4'][p]['last'] for p in ps)}/{len(ps)};"
          f"  one agent tokens {st.mean(S[p]['dt'] for p in ps):.0f}")
ps2 = [p for p in S if S[p]["hops"] == 2]; ps34 = [p for p in S if S[p]["hops"] > 2]
d2 = sum(C["O4"][p]["em"] - S[p]["em"] for p in ps2); d34 = sum(C["O4"][p]["em"] - S[p]["em"] for p in ps34)
print(f"   swarm minus one agent: 2 hops {d2:+.0f}, 3-4 hops {d34:+.0f}")

# ------------------------------------------------------------------------------------------------------------------
print("S40  the frozen answerer, and what 1.5x needs")
kinds = Counter(x["answer_kind"] for x in C["O4"].values() if x["last"] and not x["em"])
print(f"   O4, last hop on board but answer wrong ({sum(kinds.values())}): {dict(kinds)}")
target = 1.5 * single_em / 50
print(f"   1.5x of one agent = {target:.2f}")
for qL in (LED["O4"]["qL"], LED["U0"]["qL"]):
    qn = LED["O4"]["qn"]
    need = (target - qn) / (qL - qn)
    need1 = (single_em / 50 - qn) / (qL - qn)
    print(f"   q_L = {qL:.3f}, q_notL = {qn:.3f}: P(L) needed for 1.5x {need:.2f}; to equal one agent {need1:.2f}")
w1 = LED["O4"]["lastw1"] / 50
for qL in (LED["U0"]["qL"],):
    need = (target - LED["O4"]["qn"]) / (qL - LED["O4"]["qn"])
    r = (need - w1) / (1 - w1)
    print(f"   with q_L = {qL:.3f}: the relay must post the missing last hop in r >= {r:.2f} of the tasks it is missing after wave 1"
          f" (wave-1 P(L) {w1:.2f})")
need_eq = (single_em / 50 - LED["O4"]["qn"]) / (LED["O4"]["qL"] - LED["O4"]["qn"])
print(f"   with today's q_L: equalling one agent needs r >= {(need_eq - w1)/(1 - w1):.2f}")
check("with today's q_L, 1.5x is out of reach even with P(L) = 1", LED["O4"]["qL"] < target)
r_meas = (LED["O4"]["L"] - LED["O4"]["lastw1"]) / (50 - LED["O4"]["lastw1"])
print(f"   measured relay: last hops added after wave 1 {LED['O4']['L'] - LED['O4']['lastw1']} of {50 - LED['O4']['lastw1']} missing -> r = {r_meas:.3f}")

# ------------------------------------------------------------------------------------------------------------------
print("S41  what readers do once a board exists (waves >= 2), and how much of it is thrown away")
for name in ("U0", "O4"):
    v = list(C[name].values())
    ck = Counter()
    for x in v:
        for w in x["waves"][1:]:
            ck.update(w["checks"])
    tot = sum(ck.values())
    stop2 = sum(len(x["waves"]) == 2 for x in v)
    unused = sum(w["unused"] for x in v for w in x["waves"])
    reader_calls = sum(w["n"] for x in v for w in x["waves"])
    print(f"   {name}: waves >= 2 reader outputs {tot}: not located in own share {ck['sentence_not_located']} ({ck['sentence_not_located']/tot:.2f}),"
          f" posted {ck['posted']} ({ck['posted']/tot:.3f}), NONE {ck['none']};  tasks answered at wave 2: {stop2}/50;"
          f"  reader outputs discarded because the answerer answered in the same batch: {unused} of {reader_calls}")
print("   A3'' probe (TRAIN_A12_REPORT.md, restart): wave-1 last hop unassisted / with the penultimate card injected:"
      " update 0 4/36 / 2/36, update 2 14/36 / 7/36, update 4 15/36 / 12/36")

# ------------------------------------------------------------------------------------------------------------------
print("S42  where the learning signal of arm O goes (role masses from the update summaries) and what the critic rewards")
for u, roles in sorted(D["roles"].items(), key=lambda kv: int(kv[0])):
    tot = sum(r["positive_mass"] for r in roles.values())
    samp = sum(r["sampled"] for r in roles.values())
    parts = ", ".join(f"{k} {r['sampled']} outputs / {r['constructed']} constructed / mass {r['positive_mass']:.1f} ({r['positive_mass']/tot:.3f})"
                      for k, r in roles.items())
    print(f"   update {u}: {samp} reader outputs, positive mass {tot:.1f}: {parts}")
m = D["critic4"]; w = m["weights"]; b0 = m["intercept"]
print(f"   critic after update 4: intercept {b0:.3f}, weights " + ", ".join(f"{n} {x:+.3f}" for n, x in zip(D['critic_features'], w)))
import math
def c(posted, qm, bm, wave, tokens, chars=600):
    z = b0 + w[0] * posted + w[1] * qm + w[2] * bm + w[3] * wave + w[4] * tokens + w[5] * chars
    return 1 / (1 + math.exp(-z))
cases = {"wave 1, NONE": c(0, 0, 0, 1, 2), "wave 1, posted, question match": c(1, 1, 0, 1, 6),
         "wave 2, value not in own share": c(0, 0, 0, 2, 8), "wave 2, NONE": c(0, 0, 0, 2, 2),
         "wave 2, posted, question match, links to a board value": c(1, 1, 1, 2, 6)}
for k, x in cases.items():
    print(f"   critic probability, {k}: {x:.3f}")
check("in wave 2 the critic hardly separates NONE from a value that is not in the reader's share",
      abs(cases["wave 2, NONE"] - cases["wave 2, value not in own share"]) < 0.03)

# ------------------------------------------------------------------------------------------------------------------
print("S43  speed ledger: one agent against the trained swarm O4")
sv = list(S.values())
t1 = sum(x["decode"] for x in sv) / sum(x["dt"] - 1 for x in sv)
print(f"   one agent: {st.mean(x['seconds'] for x in sv):.2f} s mean, {st.median(x['seconds'] for x in sv):.2f} s median;"
      f" prompt {st.mean(x['pt'] for x in sv):.0f} tokens, prefill {st.mean(x['prefill'] for x in sv):.3f} s;"
      f" output {st.mean(x['dt'] for x in sv):.0f} tokens, decoding {st.mean(x['decode'] for x in sv):.2f} s ({1000*t1:.1f} ms per token)")
hops_total = sum(x["hops"] for x in sv)
c_hop = sum(x["dt"] for x in sv) / hops_total
sec_hop = sum(x["seconds"] for x in sv) / hops_total
print(f"   one agent per hop: {c_hop:.0f} output tokens, {sec_hop:.2f} s;  mean hops {hops_total/50:.2f}")
ov = list(C["O4"].values())
print(f"   swarm O4: {st.mean(x['seconds'] for x in ov):.2f} s mean, {st.median(x['seconds'] for x in ov):.2f} s median;"
      f" -> {st.mean(x['seconds'] for x in sv)/st.mean(x['seconds'] for x in ov):.1f}x (mean), {st.median(x['seconds'] for x in sv)/st.median(x['seconds'] for x in ov):.1f}x (median)")
for i in range(2):
    ws = [x["waves"][i] for x in ov]
    print(f"   wave {i+1}: {st.mean(w['wall'] for w in ws):.3f} s;  reader prompt {st.mean(w['pt'] for w in ws):.0f} tokens"
          f" (cached {st.mean(w['ct'] for w in ws):.0f}), longest output {st.mean(w['dt_max'] for w in ws):.1f} tokens,"
          f" prefill {st.mean(w['prefill_max'] for w in ws):.3f} s, decoding {st.mean(w['decode_max'] for w in ws):.3f} s")
    an = [w["answerer"] for w in ws if "answerer" in w]
    if an:
        print(f"      answerer in the same batch: prompt {st.mean(x['pt'] for x in an):.0f} tokens, prefill {st.mean(x['prefill'] for x in an):.3f} s,"
              f" decoding {st.mean(x['decode'] for x in an):.3f} s")
rest = [sum(w["wall"] for w in x["waves"][2:]) for x in ov]
print(f"   waves 3+: {st.mean(rest):.3f} s per task on average")
tot_pt = [sum(w["pt"] + w.get("answerer", {}).get("pt", 0) for w in x["waves"]) for x in ov]
tot_ct = [sum(w["ct"] + w.get("answerer", {}).get("ct", 0) for w in x["waves"]) for x in ov]
print(f"   prompt tokens per task: swarm {st.mean(tot_pt):.0f}, one agent {st.mean(x['pt'] for x in sv):.0f} -> x{st.mean(tot_pt)/st.mean(x['pt'] for x in sv):.1f};"
      f" served from cache {sum(tot_ct)/sum(tot_pt):.3f}")
print(f"   attention block size set by vLLM for this hybrid model (log lines): {D['attention_block_size_log_lines']}")
p1 = st.mean(x["waves"][0]["pt"] for x in ov) / K; p2 = st.mean(x["waves"][1]["pt"] for x in ov) / K
print(f"   prompt per reader: wave 1 {p1:.0f} tokens, wave 2 {p2:.0f} tokens; the board adds {p2-p1:.0f} ({(p2-p1)/p2:.2f} of the wave-2 prompt)")
w1 = [x["waves"][0] for x in ov]; w2 = [x["waves"][1] for x in ov]
R1 = sum(w["pt"] for w in w1) / sum(w["prefill_max"] for w in w1)
R2 = sum(w["pt"] + w["answerer"]["pt"] for w in w2) / sum(w["answerer"]["prefill"] for w in w2)
t16 = sum(w["decode_max"] for w in w1) / sum(w["dt_max"] - 1 for w in w1)
print(f"   prefill rate: wave 1 {R1:.0f} tokens/s, wave 2 {R2:.0f} tokens/s, one agent {sum(x['pt'] for x in sv)/sum(x['prefill'] for x in sv):.0f} tokens/s;"
      f" decoding with 16 readers {1000*t16:.1f} ms per step")
pre = st.mean(w["prefill_max"] for w in w1) + st.mean(w["answerer"]["prefill"] for w in w2)
print(f"   time before the first token in waves 1-2: {pre:.2f} s of {st.mean(w['wall'] for w in w1) + st.mean(w['wall'] for w in w2):.2f} s")
alone = 0.224 + 0.0519e-3 * st.mean(x["answerer"]["pt"] for x in w2)
print(f"   arithmetic: the wave-2 answerer submitted alone, from the S35 line 0.224 s + 0.0519 ms per token: {alone:.3f} s before its first token (measured in the batch {st.mean(x['answerer']['prefill'] for x in w2):.3f} s)")
stop2 = sum(len(x["waves"]) == 2 for x in ov)
print(f"   tasks answered at wave 2: {stop2}/50; their wave-2 reader prompt tokens are discarded: {st.mean(w['pt'] for x, w in zip(ov, w2) if len(x['waves']) == 2):.0f} per task")

# ------------------------------------------------------------------------------------------------------------------
print("S44  arithmetic: speed per hop, the cost of a working relay at today's wave price, and throughput under load")
T_one = st.mean(x["seconds"] for x in sv)
need_wave = sec_hop / 5
print(f"   per hop one agent spends {sec_hop:.2f} s; a swarm wave per hop gives speed {sec_hop:.2f} / T_wave; 5x needs T_wave <= {need_wave:.2f} s")
Tw1 = st.mean(w["wall"] for w in w1); Tw2 = st.mean(w["wall"] for w in w2)
hop_mix = Counter(x["hops"] for x in sv)
T_relay_now = sum(n * (Tw1 + h * Tw2) for h, n in hop_mix.items()) / 50
print(f"   relay that works, one reader wave per hop, answerer in every later batch, today's wave cost ({Tw1:.2f} s, then {Tw2:.2f} s):"
      f" {T_relay_now:.2f} s -> {T_one/T_relay_now:.1f}x")
lean = {1: 0.91, 2: 1.28, 3: 1.66, 4: 2.03}  # check_v14 S35, Qwen, lean waves
T_lean = sum(n * lean[h] for h, n in hop_mix.items()) / 50
print(f"   same relay at the lean wave cost of S35: {T_lean:.2f} s -> {T_one/T_lean:.1f}x")
check("a working relay at today's wave cost is below 2x", T_one / T_relay_now < 2)
gpu_swarm = st.mean(tot_pt) / R2
for B, tB in ((16, t16),):
    gpu_one = st.mean(x["pt"] for x in sv) / R2 + st.mean(x["dt"] for x in sv) * tB / B
    print(f"   under load, B = {B} concurrent sequences ({1000*tB:.1f} ms per step): GPU seconds per task, swarm prefill alone {gpu_swarm:.2f},"
          f" one agent {gpu_one:.2f} -> swarm costs x{gpu_swarm/gpu_one:.1f}")

# ------------------------------------------------------------------------------------------------------------------
print("S45  arithmetic: proposition prop:speculate (ch25) with the trained board: answerer alone first, readers only after MORE")
a = stop2 / 50
t_b = Tw2
t_s = alone + st.mean(x["answerer"]["decode"] for x in w2)
print(f"   a (answer at wave 2) = {a:.2f};  t_batch = {t_b:.3f} s;  t_alone = {t_s:.3f} s (S35 line + measured answerer decoding);"
      f"  batching is faster only if a < t_alone / t_batch = {t_s/t_b:.2f}")
save = a * t_b - t_s
T_new = st.mean(x["seconds"] for x in ov) - save
print(f"   expected saving per task {save:.2f} s (reader wave time taken equal to t_batch) -> {T_new:.2f} s,"
      f" {T_one/T_new:.1f}x (mean) of one agent; accuracy unchanged because the reader outputs that are kept are the same")
check("with the trained board, the answerer should be submitted alone first", a > t_s / t_b)

print(f"\n{sum(ok for _, ok in OK)} of {len(OK)} checks passed")
