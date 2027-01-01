"""Anonymous MuSiQue first-update checks. Run python -B audit74/paired74.py 4.

The original paired reports compare two sets of *logical* positions over one
physical union. They are not additive numbers of unique inputs. Shadows are
replicated summaries of each common first batch, never extra observations.
"""
import argparse
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import re
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
HELPER = "f168e2056948947b8fc5beb2ffb2891e1bd8e868baae1261ea8b56e048270a53"
EPS = 1e-11


def load_helper():
    path = ROOT/"audit69"/"paired_seeds69.py"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != HELPER:
        raise ValueError("unrecognized paired checker")
    # Execute the same pinned bytes in memory without writing an import cache.
    module = ModuleType("paired69")
    module.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),vars(module))
    return module


v = load_helper()
need = v.need
PINS = {**v.PINS,
        3:"a55f1dc8a47b987ecb8e7f991467e681582b585b35d8c64b617b03da9ebc4579",
        4:"0933569fc57e7875f530fe6ce418771097c4814c38a59233c7b14cf949985668"}
X, Y = v.X, v.Y
KEYS = {X:"F_CS_vs_S", Y:"R0_vs_RD"}


def check_thresholds(d):
    """Joint consistency of max, threshold counts, L1 norm and signed sum."""
    n,g,h,j = [d[k] for k in ("changed","gt_1e_6","gt_1e_3","gt_1e_2")]
    peak, mass, signed = d["max_abs"],d["sum_abs"],d["sum_signed"]
    bins = (n-g,g-h,h-j,j)
    edges = (0.,1e-6,.001,.01,peak)
    floor = fsum(m*l for m,l in zip(bins,edges))
    if n:
        floor += peak - edges[max(i for i,m in enumerate(bins) if m)]
    ceil = fsum(m*min(r,peak) for m,r in zip(bins,edges[1:]))
    need(min(bins)>=0 and floor-EPS<=mass<=ceil+EPS and abs(signed)<=mass+EPS,
         "incompatible magnitude strata")
    # At least one of the two sign masses must accommodate the largest event.
    need((mass+abs(signed))/2+EPS>=peak, "peak incompatible with signed mass")


def extra_checks(doc, result):
    for key, pair in KEYS.items():
        row = doc[pair]
        t = row["teacher"]
        d = result[key]
        check_thresholds(d)
        # Check matched alias/token statistics and drift counters by stratum.
        for group in t.values():
            v.counts(group["same_input_sequences_any_token_changed"],
                     group["same_input_groups_any_token_changed"])
            for name in ("shape_changed","row_changed","ordered_batch_inputs_changed"):
                v.counts(*group[name].values())
        miss = t["edit_cascade"]["different_input"]
        need(t["all"]["different_input"] == miss and
             (key == X or not miss), "unmatched inputs outside the direct/hard edit")
        for group in ("posted_non_cascade","unposted","answerers"):
            need(row["advantages"][group]["changed"]==0, "noncascade drift")
        plans = doc["cost"]["logical"]
        tokens = plans["D" if key==X else "P"]["completion_tokens"]
        d["teacher"]["total_target_tokens"] = tokens
        d["teacher"]["unmatched_target_tokens"] = tokens-d["teacher"]["matched_tokens"]
        d["posted_non_cascade"] = row["advantages"]["posted_non_cascade"]["n"]
        need(d["other_actions"] == d["posted_non_cascade"] + result["inventory"]["unposted"]
             + result["inventory"]["answerers"], "noncascade denominator")
    need(doc["F_CS_vs_S"]["teacher"]["factual"] == doc["R0_vs_RD"]["teacher"]["factual"],
         "different factual inputs")


def single(seed, pin):
    doc, digest = v.read(v.E/"audit50"/f"paired-musique-s{seed}.json")
    need(pin is None or digest==pin, "paired evidence changed")
    # v.one verifies the primary report, equality of all available shadow
    # copies and all available linked decompositions. Never count copies.
    r = v.one(seed)
    need(r["sha256"]==digest, "report changed while reading")
    extra_checks(doc,r)
    r.pop("shadow_copies")
    r.pop("decomposition_copies")
    if r["interaction"] is not None:
        # The optional decomposition may be archived later than the shadow.
        # It is a cross-check only; don't let it change the estimand or output.
        r["interaction"].pop("decomposition",None)
    r["pinned"] = pin is not None
    return r


def leading(rows):
    """Describe concentration without access to event identities.

    The two largest per-seed maxima need not be the two largest pooled
    events. Certify this only if the residual positive and negative masses
    bound every other observation strictly below the runner-up.
    """
    mass = fsum(x["sum_abs"] for x in rows)
    signed = fsum(x["sum_signed"] for x in rows)
    ranking = sorted(range(len(rows)),key=lambda i:rows[i]["max_abs"],reverse=True)
    peaks = [rows[i]["max_abs"] for i in ranking]
    out = dict(largest_share=peaks[0]/mass if mass else None, top_two_share_lower=None,
               top_two_certified=False, top_two_signed_sum=None, remaining_signed_sum=None)
    if len(peaks)<2 or not peaks[1]:
        return out
    out["top_two_share_lower"] = fsum(peaks[:2])/mass
    if len(peaks)>2 and peaks[2]+EPS>=peaks[1]:
        return out
    contributions = []
    for i in ranking[:2]:
        row = rows[i]
        z = row["max_abs"]
        p,n = [(row["sum_abs"]+sign*row["sum_signed"])/2 for sign in (1,-1)]
        if min(p,n)+EPS>=z:
            return out
        sign = 1 if p>=n else -1
        if max(max(p,n)-z,min(p,n))+EPS >= peaks[1]:
            return out
        contributions.append(z*sign)
    out.update(top_two_certified=True,top_two_signed_sum=fsum(contributions),
               remaining_signed_sum=signed-fsum(contributions))
    return out


def int_totals(rows, keys):
    return {key:sum(r[key] for r in rows) for key in keys}


def reduce_pair(runs,key):
    rows = [r[key] for r in runs]
    tc = [d["teacher"] for d in rows]
    out = int_totals(rows, ("cascades","other_actions","other_changes","posted_non_cascade",
                            *v.DELTAS[:4],*v.SIGNS[:3]))
    q = [d["affected_questions"] for d in rows]
    out.update(teacher=int_totals(tc,tc[0].keys()),
               affected_question_seed_pairs=sum(q),
               distinct_changed_questions_bounds=[max(q),min(16,sum(q))],
               affected_rollout_seed_pairs=sum(d["affected_episodes"] for d in rows),
               sum_signed=fsum(d["sum_signed"] for d in rows),
               sum_abs=fsum(d["sum_abs"] for d in rows),
               max_abs=max(d["max_abs"] for d in rows),
               concentration=leading(rows))
    check_thresholds(out)
    return out


def reduce_joint(runs):
    inter = [r["interaction"] for r in runs]
    marginal = [r["paired_only_overlap"] for r in runs]
    improved = [d["changed_root_overlap"] if d else b for d,b in zip(inter,marginal)]
    def add(intervals):
        return [sum(xs) for xs in zip(*intervals)]
    totals = dict(paired_only_overlap=add(marginal),changed_root_overlap=add(improved),
                  all_shadows_available=all(inter),
                  sum_signed=fsum(r[Y]["sum_signed"]-r[X]["sum_signed"] for r in runs))
    if not all(inter):
        # Missing interaction evidence is not a zero. Aggregate only bounds
        # for the whole requested prefix, not a favorable complete-case set.
        return totals
    totals.update(int_totals(inter,("changed","gt_1em3")))
    totals["sum_abs"] = fsum(d["sum_abs"] for d in inter)
    for name in ("common_equal_nonzero","common_unequal_nonzero","exclusive"):
        totals[name] = add([d[name] for d in inter])
    totals["opposite_delta_bounds"] = [
        sum(bool(d["unique_delta_direction"]) for d in inter),totals["common_unequal_nonzero"][1]]
    return totals


def verify(k=4, *, pin5=None):
    """Require reports for seeds 1..k. Optional SHA-256 pin for the fifth.

    If omitted the fifth digest is reported, not independently authenticated.
    """
    need(type(k) is int and 1<=k<=5, "seed prefix")
    need(pin5 is None or (k==5 and isinstance(pin5,str) and re.fullmatch("[0-9a-f]{64}",pin5)),
         "invalid fifth pin or seed prefix")
    runs = [single(i,PINS.get(i,pin5)) for i in range(1,k+1)]
    inventory = int_totals([r["inventory"] for r in runs],runs[0]["inventory"].keys())
    totals = dict(inventory=inventory,rollout_seed_pairs=sum(r["rollouts"] for r in runs),
                  question_seed_pairs=16*k, distinct_training_questions=16,
                  contrasts={key:reduce_pair(runs,key) for key in KEYS},
                  interaction=reduce_joint(runs))
    return dict(status="paired_checked",checker_sha256=HELPER,by_seed={str(r["seed"]):r for r in runs},
                pooled=totals,notes=[
                    "One shared first batch per seed. The fixed 16 questions recur, four rollouts per question per seed.",
                    "X=S minus F-CS. Y=RD minus R0. Interaction=Y minus X. No later updates or QA performance.",
                    "Logical teacher positions include all aliases. Do not sum across contrasts as distinct inputs.",
                    "R0 and RD reuse the same measured inputs but can select different board scores.",
                    "Counts refer to advantages before optimizer weighting. A sign reversal within a pair differs from opposite X and Y.",
                    "Top-two removal describes sensitivity only. It does not change the full-sample estimate.",
                    "Only the primary digest for each seed enters the output. Optional shadow copies are checked, not counted."])


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("k",nargs="?",default=4,type=int)
    p.add_argument("--pin5")
    args = p.parse_args(argv)
    try:
        result = verify(args.k,pin5=args.pin5)
        print(json.dumps(result,sort_keys=True,allow_nan=False,indent=2))
        return 0
    except FileNotFoundError:
        print(json.dumps(dict(status="incomplete")))
        return 2
    except (ValueError,KeyError,TypeError,IndexError,OverflowError,OSError,AttributeError) as exc:
        print(json.dumps(dict(status="failed",reason=type(exc).__name__)))
        return 1


if __name__=="__main__":
    raise SystemExit(cli())

