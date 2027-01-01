"""Descriptive paired contrasts on sealed, labeled relay53 output. No file writer.

contrast(runs, keys, protocol=...) accepts runs[arm][paired_seed] containing
either all seven raw branches or an ordered sequence of extract() records.
For streaming, concatenate extract(rows, keys_slice, protocol=...) results
in assignment order, with each call covering a complete inference batch.
Question and family labels, if supplied, are vectors aligned with keys.
Keep intermediate records private. Only contrast() emits anonymous summaries.
"""
from collections import defaultdict
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
import math
from pathlib import Path


def checked(ok,reason):
    if not ok:
        raise ValueError(reason)


def load_scoring():
    path = Path(__file__).resolve().parents[1]/"relay53/score53.py"
    checked(sha256(path.read_bytes()).hexdigest()=="f17d0610170ede3a753c38dd382d0357a98404f7292823d036371b3f55c8f98f",
            "relay53 scoring revision changed")
    spec = spec_from_file_location("_score53",path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sc = load_scoring()
old = sc.old
ARMS = ("F-CS","S","R0","RD")
EFFECTS = ("D0","D1","interaction")
BRANCHES = sc.BRANCHES
MAIN = ("terminal_correct","mediator_correct","em","linked_mid_terminal","linked_all",
        "linked_all_and_em","linked_all_no_early_exposure")
AUX = ("terminal_called","mediator_called","terminal_rejected","mediator_rejected",
       "early_stop","unparsed","early_mid_visible","early_answer_visible","em_without_link")
CHANGES = ("final_text_changed","parsed_answer_changed","first_board_changed",
           "final_board_changed","different_stop_wave","any_matching_request",
           "any_matching_request_reply_changed")
CUTS = tuple((a,b) for a in ("sham","factual") for b in ("drop_both","drop_primary"))
REPEATS = (("factual","rerun"),("factual","sham"))


class Observation:
    """Compact internal record, not an export format. Does not retain raw text."""
    __slots__ = ("binding","protocol","initial","calls","values")

    def __init__(self,key,protocol,initial,calls,values):
        self.binding = sc.digest(key)
        self.protocol = protocol
        self.initial = initial
        self.calls = calls
        self.values = values


def measure(row,key,protocol):
    writes = {(w["wave"],r["reader"]):r for w in row["waves"] for r in w["readers"]}
    fn = sc.fixed_observations if protocol==sc.FIXED else old.outcomes
    return fn(row,key,writes)


def extract(rows,keys,*,protocol):
    """Validate a batch before creating any observations. No eligibility filters."""
    summary = sc.score(rows,keys,protocol=protocol)["groups"]["all"]
    out = []
    for i,k in enumerate(keys):
        raw = {b:rows[b][i] for b in BRANCHES}
        obs = {b:measure(row,k,protocol) for b,row in raw.items()}
        initial = tuple(w["request_sha256"] for w in raw["factual"]["audit52"]["first_wave"])
        calls = {}
        for row in raw.values():
            for c in row["audit52"]["calls"]:
                setting = (c["seed"],c["cap"],c["adapter"])
                checked(calls.setdefault(c["action"],setting)==setting,"action settings differ by branch")
        values = {b+"."+m:obs[b][m] for b in BRANCHES for m in MAIN+AUX}
        for a,b in CUTS+REPEATS:
            prefix = a+"_minus_"+b+"."
            for m in MAIN:
                values[prefix+m] = obs[a][m]-obs[b][m]
            if (a,b) in REPEATS:
                changes = old.comparison(raw[a],raw[b],obs[a],obs[b])
                repeat = a+"_vs_"+b+"."
                for m in MAIN:
                    values[repeat+m+"_disagree"] = int(obs[a][m]!=obs[b][m])
                for m in CHANGES:
                    values[repeat+m] = changes[m]
        out.append(Observation(k,protocol,initial,calls,values))
    for b in BRANCHES:
        for m in MAIN+AUX:
            checked(sum(x.values[b+"."+m] for x in out)==summary["branches"][b]["counts"][m],
                    "branch count does not reproduce relay53")
    for a,b in CUTS+REPEATS:
        name = a+"_minus_"+b
        for m in MAIN:
            checked(sum(x.values[name+"."+m] for x in out)/len(out)==summary["paired"][name]["delta"][m],
                    "paired endpoint does not reproduce relay53")
    return out


def labels(keys,question_ids,family_ids):
    # The original development fixture uses a single codebook. A world is
    # defined before any source treatment or presentation changes.
    if family_ids is None:
        family_ids = [tuple(tuple(k[s]) for s in ("x","y","z")) for k in keys]
    if question_ids is None:
        question_ids = [(f,k["i"],tuple(k["p"]),tuple(k["q"])) for f,k in zip(family_ids,keys,strict=True)]
    checked(len(question_ids)==len(family_ids)==len(keys),"group vector length")
    qlist,flist = {},{}
    belonging = {}
    locations = []
    for q,f in zip(question_ids,family_ids,strict=True):
        checked(q is not None and f is not None,"missing grouping label")
        qi = qlist.setdefault(q,len(qlist))
        fi = flist.setdefault(f,len(flist))
        checked(belonging.setdefault(qi,fi)==fi,"one question crosses template families")
        locations.append((qi,fi))
    return locations


def prepare(runs,keys,protocol):
    checked(isinstance(runs,dict) and set(runs)==set(ARMS),"expected exactly four named arms")
    seeds = sorted(runs[ARMS[0]])
    checked(seeds and all(type(s) is int and s>=0 for s in seeds),"expected integer paired seed indices")
    out = {}
    for arm in ARMS:
        checked(set(runs[arm])==set(seeds),"incomplete paired seed set")
        for s in seeds:
            source = runs[arm][s]
            obs = extract(source,keys,protocol=protocol) if isinstance(source,dict) else source
            checked(isinstance(obs,(tuple,list)) and len(obs)==len(keys),"missing or extra assignments")
            for x,k in zip(obs,keys,strict=True):
                checked(isinstance(x,Observation) and x.binding==sc.digest(k) and x.protocol==protocol,
                        "wrong assignment, order or protocol")
            out[arm,s] = obs
    columns = tuple(out[ARMS[0],seeds[0]][0].values)
    for i in range(len(keys)):
        for s in seeds:
            base = out[ARMS[0],s][i]
            settings = {}
            for arm in ARMS:
                x = out[arm,s][i]
                checked(x.initial==base.initial,"different initial reader requests within a paired seed")
                checked(tuple(x.values)==columns,"incompatible observations")
                for action,config in x.calls.items():
                    checked(settings.setdefault(action,config)==config,"different paired action settings")
    return out,seeds,columns


def paired(data,i,seed):
    """Form each contrast before any pooling, including interaction."""
    def subtract(a,b):
        return [x-y for x,y in zip(a,b,strict=True)]
    v = {a:list(data[a,seed][i].values.values()) for a in ARMS}
    v["D0"] = subtract(v["S"],v["F-CS"])
    v["D1"] = subtract(v["RD"],v["R0"])
    v["interaction"] = subtract(v["D1"],v["D0"])
    return v


def mean(matrices):
    return {arm:[math.fsum(values)/len(matrices) for values in
                 zip(*(m[arm] for m in matrices),strict=True)] for arm in ARMS+EFFECTS}


def group(data,idx,locations,seeds,columns):
    by_question = defaultdict(list)
    by_family = defaultdict(list)
    for i in idx:
        by_question[locations[i][0]].append(i)
    units = []
    for q,cases in by_question.items():
        f = locations[cases[0]][1]
        by_family[f].append(len(units))
        # Store compact vectors in the order specified once by the top-level columns.
        seed_values = {str(s):mean([paired(data,i,s) for i in cases]) for s in seeds}
        units.append(dict(question=q,family=f,n_assignments=len(cases),by_seed=seed_values))
    def pool(selected):
        by_seed = {str(s):mean([units[j]["by_seed"][str(s)] for j in selected]) for s in seeds}
        return dict(n_assignments=sum(units[j]["n_assignments"] for j in selected),
                    n_questions=len(selected),by_seed=by_seed,mean=mean(list(by_seed.values())))
    families = [dict(family=f,**pool(selected)) for f,selected in by_family.items()]
    summary = pool(range(len(units)))
    def named(matrix):
        return {a:dict(zip(columns,v,strict=True)) for a,v in matrix.items()}
    summary["mean"] = named(summary["mean"])
    summary["by_seed"] = {s:named(x) for s,x in summary["by_seed"].items()}
    return dict(**summary,n_families=len(families),families=families,questions=units)


def contrast(runs,keys,*,protocol,question_ids=None,family_ids=None):
    """Question-weighted analysis, with all five assigned conditions kept separate.

    Seeds are paired integer indices. Without explicit grouping, the family
    is the three codebooks and the question is that family plus (i,p,q).
    Explicit IDs must be hashable, aligned with keys and assigned before results.
    This is an analysis helper. It selects no primary endpoint and tests no null.
    """
    checked(protocol in (sc.NATURAL,sc.FIXED),"one readout protocol per analysis")
    checked(isinstance(keys,list) and keys,"missing assignment inventory")
    for k in keys:
        old.validate_key(k)
    checked(len({k["id"] for k in keys})==len(keys),"duplicate assignment")
    checked({k["kind"] for k in keys}==set(sc.KINDS),"expected all five assigned conditions")
    location = labels(keys,question_ids,family_ids)
    observations,seeds,columns = prepare(runs,keys,protocol)
    groups = {}
    for kind in sc.KINDS:
        idx = [i for i,k in enumerate(keys) if k["kind"]==kind]
        groups[kind] = group(observations,idx,location,seeds,columns)
    return dict(schema=1,protocol=protocol,n_assignments=len(keys),
                n_questions=len({q for q,_ in location}),n_families=len({f for _,f in location}),
                seed_indices=seeds,columns=list(columns),groups=groups,
                definitions={"D0":"S minus F-CS","D1":"RD minus R0","interaction":"D1 minus D0",
                    "question":"supplied" if question_ids is not None else "family plus i,p,q",
                    "family":"supplied" if family_ids is not None else "X,Y,Z codebooks"},
                notes=[
                    "Separate preassigned conditions and readout schedules. No pooled effect or p-values.",
                    "Means are fractions or signed differences, not percentages. All assigned cases enter.",
                    "Pair within rendering and seed, average renderings within question, then questions "
                    "equally within condition. Average paired seeds equally and show each seed separately.",
                    "Question and family records share anonymous ordinals across conditions in this output. "
                    "Their numeric vectors follow columns. Family summaries use equal question weights.",
                    "Terminal and mediator success require correct accepted reports in waves 3 and 2. "
                    "Links record actual trigger eligibility, not a claim of causal use.",
                    "Repeat disagreement counts any change in the specified binary endpoint. Signed changes "
                    "can cancel. Reruns keep action seeds and are not independent draws.",
                    "Keep intact and suppressed levels beside each communication gap. Lower suppressed "
                    "accuracy alone can enlarge a gap. Never count suppression itself as cooperation."
                ])

