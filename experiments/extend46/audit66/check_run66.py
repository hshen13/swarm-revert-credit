"""Read-only check of one complete MuSiQue training arm. No sibling-arm requirement.

    python -B audit66/check_run66.py RD-s2

Exit 0 checked, 1 inconsistent/invalid, 2 missing evidence. Checks local
anonymous releases and their cross-links only. The source receipt remains
the trust boundary. No checkpoints, private rows, QA dev scores or GPU.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sys

J = Path(__file__).resolve().parents[1]
E = J / "evidence"
sys.path[:0] = [str(J / "audit62"), str(J / "audit63")]
import check as c
import validate as v
import timing63

need = c.need
COST = "e37f616c388d85b58ba280173acdec3d29db501f837771c43519f22e85e2742f"
TIMING = "038a1129ad240cd9485b3042c2713f2b85c71beb0bc7bdc992fba52219967a5a"
SIGNAL = "3949bbfcfc6f9853d14efa3961e2860ad2a19bddc156ec3c27e8f8407375952f"
GROUPS = "c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa"
CODE = {**c.SCRIPTS, "audit61/groups8.py": GROUPS,
        "audit62/run_cost.py": COST, "audit62/credit_signal.py": SIGNAL,
        "audit50/cost.py": "87c3e70b545a095a52c560276076cab67e649d150974aab5d9bfa38d76143f96",
        "audit63/timing63.py": TIMING}
COMBINED = {"R0-s1", "RD-s1"}
COMMON = set("""alias_sequences all_plans_alias_sequences answerer_calls credit_seconds edits elapsed_this_attempt
empty final_cut logical_alias_sequences logical_teacher_input logical_teacher_target microbatches no_action_steps
old_policy_completion_tokens old_policy_prompt_tokens optimizer_completion_tokens optimizer_prompt_tokens
optimizer_steps policy_cached_input policy_calls policy_cuts policy_input policy_output policy_trajectories
posts questions reader_calls rollout_seconds scored_boards steps teacher_input teacher_padded_positions
teacher_padding teacher_target train_em union_plan_corrections unparsable zero_factual zero_gradient_steps""".split())
REPAIR = set("""avoided_cascades hard_cascades lost_descendants partial_rescues r0_candidates r0_insertions
r0_repaired rd_candidates rd_cascades rd_insertions rd_repaired saved_descendants substituted_roots""".split())


def files(head):
    need(type(head) is str and re.fullmatch(r"(R0|RD|S|F-CS)-s[1-5]",head), "invalid head")
    suffix = "2-s1" if head in COMBINED else head
    names = dict(receipt=E/f"fit50/verified/musique/{head}.json",
                 rescue=E/f"audit61/rescue-musique-{head}.json",
                 decomposition=E/f"audit51/decomp-musique-{head}.json",
                 signal=E/f"audit62/signal-musique-{head}.json",
                 timing=E/f"audit63/timing-musique-{head}.json",
                 cost=E/f"audit62/cost-musique-{suffix}.json")
    names.update({str(i):E/f"audit50/shadow-musique-{head}-{i}.json" for i in range(1,9)})
    if head == "R0-s1":
        names["prefix"] = E/"audit61/rescue-musique-R0-s1-u6.json"
    return names


def zero_steps(row):
    t, zero = row["totals"], row["zero_steps"]
    need(type(zero) is list and len(zero) == t["zero_gradient_steps"] <= 64, "zero gradient steps")
    order = []
    for cell in zero:
        need(set(cell) == {"update","epoch","batch","samples","binary_rollouts","actions","proposed",
                           "posts","cut","zero_factual","em_count"}
             and all(c._natural(n) for n in cell.values()), "zero-step schema")
        u,e,b = cell["update"],cell["epoch"],cell["batch"]
        need(1 <= u <= 8 and 1 <= e <= 2 and 1 <= b <= 4 and cell["samples"] == 16
             and cell["binary_rollouts"] == 0 and max(cell["em_count"],cell["zero_factual"]) <= 16
             and max(16*16,cell["cut"],cell["posts"]) <= cell["proposed"] <= 16*64
             and cell["actions"] <= cell["proposed"]+16*3, "zero-step counts")
        order.append((u,e,b))
    need(order == sorted(set(order)) and t["no_action_steps"] == sum(z["actions"] == 0 for z in zero),
         "duplicate zero step or incorrect empty count")
    # Training traverses each trajectory twice. Epochs are optimizer exposures.
    for source,total in (("em_count","train_em"),("posts","posts"),("proposed","reader_calls"),
                         ("zero_factual","zero_factual"),("cut","policy_cuts")):
        need(sum(z[source] for z in zero) <= 2*t[total], "zero-step upper bound")


def cost(head, doc, profile, union):
    names = COMBINED if head in COMBINED else {head}
    need(doc["scope"] == "MuSiQue training only" and doc["script"] == COST and
         doc["runtime"] == c.RUNTIME and set(doc["runs"]) == names, "cost source or scope")
    row = doc["runs"][head]
    need(row["receipt"] == profile["pins"]["receipt"] and row["first_union"] == union, "cost provenance")
    t, z, d = row["totals"],profile["structural"],profile["static_credit"]
    repair = head.split("-s")[0] in ("R0","RD")
    need(set(t) == (COMMON | REPAIR if repair else COMMON), "cost schema")
    for key,n in t.items():
        if key in ("rollout_seconds","credit_seconds","elapsed_this_attempt"):
            need(type(n) in (float,int) and isfinite(n) and n >= 0, "invalid duration")
        else:
            need(c._natural(n), "invalid cost count")
    need(t["elapsed_this_attempt"] == profile["elapsed_this_attempt"]
         and (t["steps"],t["optimizer_steps"],t["questions"],t["policy_trajectories"]) == (8,64,128,512),
         "training scope")
    readers, answers, calls = t["reader_calls"],t["answerer_calls"],t["policy_calls"]
    need(16*512 <= readers <= 64*512 and 512 <= answers <= 3*512 and readers+answers == calls
         and t["final_cut"] <= min(512,t["policy_cuts"]) and t["policy_cuts"] <= calls
         and t["policy_cuts"]-t["final_cut"] <= calls-512
         and t["policy_cached_input"] <= t["policy_input"]
         and calls+31*t["policy_cuts"] <= t["policy_output"] <= readers*64+answers*32,
         "policy calls, cuts or tokens")
    need(max(t[k] for k in ("zero_factual","train_em","empty","unparsable")) <= 512
         and t["posts"] == t["edits"] == z["roots"] <= readers
         and 512-t["empty"] <= t["posts"] <= 64*(512-t["empty"]), "trajectory accounting")
    need(t["alias_sequences"] == profile["teacher_sequences"] and
         t["microbatches"] <= t["alias_sequences"] <= 8*t["microbatches"]
         and t["union_plan_corrections"] == d["repaired_cascades"]
         and t["scored_boards"] == 512+t["posts"]+(t["union_plan_corrections"] if repair else 0)
         and t["scored_boards"] <= t["logical_alias_sequences"]
         and max(t["logical_alias_sequences"],t["alias_sequences"]) <= t["all_plans_alias_sequences"]
         and t["all_plans_alias_sequences"] >= 4*512+3*t["posts"]+t["union_plan_corrections"],
         "teacher projection or deduplication")
    need(t["teacher_input"]+t["teacher_target"]+t["teacher_padding"] == t["teacher_padded_positions"]
         and t["teacher_padded_positions"] <= 40960*t["alias_sequences"]
         and min(t["teacher_input"],t["teacher_target"]) >= t["alias_sequences"]
         and min(t["logical_teacher_input"],t["logical_teacher_target"]) >= t["logical_alias_sequences"]
         and all(t["optimizer_"+s] == 2*t["old_policy_"+s] for s in ("prompt_tokens","completion_tokens")),
         "teacher or optimizer tokens")
    if repair:
        need(t["hard_cascades"] == z["hard_cascades"] and t["rd_cascades"] == d["repaired_cascades"]
             and t["avoided_cascades"] == z["fully_restored_roots"] and
             t["partial_rescues"]+t["avoided_cascades"] == z["roots_with_rescue"]
             and t["saved_descendants"] == z["saved_original_descendants"]
             and t["lost_descendants"]+t["saved_descendants"] == z["hard_lost"]
             and t["rd_repaired"] == z["roots_with_insertion"] and t["rd_insertions"] == z["inserted"]
             and t["substituted_roots"] == t["r0_repaired"] and
             all(t[k+"_repaired"] <= min(t["posts"],t[k+"_insertions"]) and
                 t[k+"_insertions"] <= t[k+"_candidates"] for k in ("r0","rd")), "repair costs")
    zero_steps(row)
    return t


def timing(head, doc, profile, rescue):
    need(doc["script"] == TIMING and doc["rescue"] == profile["pins"]["rescue"]
         and set(doc["heads"]) == {head}, "timing provenance")
    t = c._counts(doc["heads"][head])
    allowed = set("roots cascades descendants rescued direct indirect joint_lost self no_match too_late too_early mixed_time".split())
    need(all(k in allowed or re.fullmatch("delay_[1-9][0-9]*",k) for k in t), "timing fields")
    timing63.verify(t,rescue["baseline"])
    need(sum(n for k,n in t.items() if k.startswith("delay_")) == t["too_late"]
         and t["rescued"] == profile["structural"]["saved_original_descendants"], "timing accounting")
    return t


def signals(head, profile, doc):
    need(doc["script"] == SIGNAL and doc["dependencies"] == {**c.SCRIPTS,"audit61/groups8.py":GROUPS},
         "signal code")
    sections = v.validate(head,profile)
    d, z = profile["static_credit"],profile["structural"]
    a = sections["all"]["counts"]
    need(a["R0_vs_FCS_changed"] == d["direct_score_changed"] and a["RD_vs_S_changed"] == d["recursive_score_changed"]
         and a["hard_sign_flips"] == d["hard_sign_flips"] and a["repaired_sign_flips"] == d["repaired_sign_flips"]
         and a["deep"] == sections["deep"]["counts"]["roots"]
         and a["with_indirect"] == sections["indirect_rescue"]["counts"]["roots"]
         and sections["partial_rescue"]["counts"]["roots"] == z["roots_with_rescue"] - z["fully_restored_roots"],
         "signal strata binding")
    for group, event in (("all","roots"),("cascade","hard_cascades"),("deep","deep"),
                         ("any_rescue","roots_with_rescue"),("full_rescue","fully_restored_roots")):
        need(sections[group]["questions"]["roots"] == profile["questions"].get(event,0), "question support")
    for section in sections.values():
        t = section["counts"]
        active = t["roots"] - t["all_gates_off"]
        need(0 <= t["readmission_gate_change"] <= t["any_gate_change"] <= active
             and t["hard_sign_flips"] <= t["S_vs_FCS_changed"]
             and t["repaired_sign_flips"] <= t["RD_vs_R0_changed"]
             and all(x["changed"] <= active and x["affected_rollouts"] <= 4*x["affected_questions"]
                     for x in section["contrasts"].values()), "signal gates or sign")
    return sections


def audit(head):
    names = files(head)
    missing = [k for k,p in names.items() if not p.is_file()]
    if missing:
        return dict(head=head,status="missing",missing=["shadow_"+k if k.isdigit() else k for k in missing])
    need(__debug__, "timing checks require enabled assertions")
    need(all(v.h(J/path) == pin for path,pin in CODE.items()),"source drift")
    pins = {k:v.h(p) for k,p in names.items()}
    result = c.check([head])
    p = result["runs"][head]
    need(all(pins[k] == pin for k,pin in p["pins"].items()),"inconsistent receipt")
    union = result["first_update"][head[-1]]["union_sha256"]
    g = signals(head,p,v.read(names["signal"]))
    t = cost(head,v.read(names["cost"]),p,union)
    tm = timing(head,v.read(names["timing"]),p,v.read(names["rescue"]))
    need(pins == {k:v.h(path) for k,path in names.items()}, "inputs changed during check")
    fingerprint = sha256(json.dumps(pins,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    z = p["structural"]
    def summary(group):
        row = g[group]
        m,q = row["counts"],row["questions"]
        return dict(roots=m["roots"],questions=q["roots"],all_gates_off=m["all_gates_off"],
                    S_minus_FCS=m["S_vs_FCS_changed"],RD_minus_R0=m["RD_vs_R0_changed"],
                    interaction=m["interaction_changed"],interaction_questions=q["interaction_changed"])
    return dict(status="checked",head=head,evidence_sha256=fingerprint,
                scope="Training only. Counts of static credit changes and structural rescues. No new answers.",
                training={k:t[k] for k in ("steps","questions","policy_trajectories","optimizer_steps","policy_calls",
                          "reader_calls","answerer_calls","policy_cuts","final_cut","empty","unparsable",
                          "zero_gradient_steps","no_action_steps","zero_factual","alias_sequences","elapsed_this_attempt")},
                structure=dict(roots=z["roots"],hard_cascades=z["hard_cascades"],
                    after_readmission=p["static_credit"]["repaired_cascades"],hard_lost=z["hard_lost"],
                    fully_restored_roots=z["fully_restored_roots"],saved_descendants=z["saved_original_descendants"],
                    direct=z["saved_direct"],indirect=z["saved_indirect"],saved_beyond_next=z["saved_beyond_next"],
                    joint_lost=tm["joint_lost"],too_late=tm["too_late"],too_early=tm["too_early"],
                    self_only=tm["self"],no_match=tm["no_match"],mixed_time=tm["mixed_time"]),
                static={k:summary(k) for k in ("all","deep","any_rescue")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head")
    arg = parser.parse_args()
    try:
        result = audit(arg.head)
        print(json.dumps(result,separators=(",",":"),allow_nan=False))
        return 2 if result["status"] == "missing" else 0
    except FileNotFoundError:
        print(json.dumps(dict(status="missing",reason="dependency or artifact unavailable")))
        return 2
    except (AssertionError,ValueError,TypeError,KeyError,AttributeError,IndexError,OverflowError,OSError) as exc:
        print(json.dumps(dict(status="failed",reason=type(exc).__name__)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
