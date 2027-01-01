"""Additional, conjunctive activation gate for the frozen relay55 experiment.

The HF control pair must be collected twice independently. Scores alone
cannot attest to process independence, checkpoint binding or cache resets.
Weak or noisy HF rows remain in all aggregate checks, but no per-request
activation claim is justified for those rows. No model or data loading.
"""
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path


LEGACY_SHA256 = "89075dde17c13a53d9d9624cd0bc1b08ff0675a637503e9f5c2cb9806660954d"
POLICY_SHA256 = "ddf574803136c8e94e06d0d7faab0e3e519f58d9837fa4df86d190d15a57e3ea"


def _original():
    src = Path(__file__).resolve().parents[1]/"relay55"/"activation.py"
    if sha256(src.read_bytes()).hexdigest()!=LEGACY_SHA256:
        raise ValueError("unrecognized frozen gate")
    spec = spec_from_file_location("_frozen_gate55",src)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old = _original()
check,digest,mae = old.check,old.digest,old.error
RUNS = ("hf_off","hf_on","hf_off_repeat","hf_on_repeat",*old.RUNS[2:])
MIN_SIGNAL, NOISE, CONTRAST, DISTANCE = .001,8,.35,.20
RATIO, DISTINCT = 3,4


def policy():
    return dict(schema=1,unit="nats per target token",runs=list(RUNS),
                frozen_code_sha256=LEGACY_SHA256,frozen_policy_sha256=digest(old.policy()),
                required_frozen_passes=["original_hf","independent_hf_repeat"],
                scope=["source","other","answerer","all"],
                eligible_if="minimum of four HF off/on MAEs >= both floors",
                minimum_signal=MIN_SIGNAL,repeat_multiple=NOISE,
                hf_noise="max of on and off repeat MAEs",
                minimum_eligible_fraction=.5,minimum_distinct_eligible=DISTINCT,
                check_each_eligible=True,
                max_signed_difference_mae_over_hf_signal=CONTRAST,
                compare_all_hf_and_serving_pairs=True,
                serving_noise="max repeat MAE over both endpoints and all three routes",
                serving_floor="minimum endpoint MAE >= both floors",
                max_route_error_over_minimum_separation=DISTANCE,
                min_opposite_over_route_error_strict=RATIO,
                weak_hf="aggregate checks only, no individual activation claim",
                independence="two separate HF executions, external provenance required")


def _references(scores,prefix):
    on,off = old.paired_modes(prefix+"on"),old.paired_modes(prefix+"off")
    return [old.delta(scores[a],scores[b]) for a in on for b in off]


def _size(vector):
    return mae(vector,[0.]*len(vector))


def _noise(scores,names):
    return max(mae(scores[k],scores[k+"_repeat"]) for k in names)


def _probe(item,scores):
    # Deciding eligibility cannot depend on the outcome being checked.
    hf = _references(scores,"hf_")
    signal = min(map(_size,hf))
    jitter = _noise(scores,("hf_on","hf_off"))
    eligible = signal>=max(MIN_SIGNAL,NOISE*jitter)
    summary = dict(eligible=eligible,signal=signal,hf_jitter=jitter,failures=[],inconclusive=[])
    if not eligible:
        return summary
    live = _references(scores,"")
    separation = min(map(_size,live))
    variation = _noise(scores,old.VLLM)
    err = max(mae(x,y)/_size(y) for x in live for y in hf)
    summary.update(separation=separation,serving_jitter=variation,worst_contrast_fraction=err)
    if err>CONTRAST:
        summary["failures"].append("signed_activation")
    if separation<max(MIN_SIGNAL,NOISE*variation):
        summary["inconclusive"].append("weak_or_noisy_serving")
    for route in old.ROUTES:
        expected,other = ("on","off") if old.enabled(route,item) else ("off","on")
        mixed = old.paired_modes(route)
        near = max(mae(scores[k],scores[t]) for k in mixed for t in old.paired_modes(expected))
        far = min(mae(scores[k],scores[t]) for k in mixed for t in old.paired_modes(other))
        if near>DISTANCE*separation or far<=RATIO*near:
            summary["failures"].append(route+".wrong_endpoint")
    return summary


def _group(manifest,probes,indices):
    selected = [i for i in indices if probes[i]["eligible"]]
    distinct = {(manifest[i]["prompt_sha256"],manifest[i]["completion_sha256"]) for i in selected}
    reasons = {}
    for name in ("failures","inconclusive"):
        reasons[name] = dict(sorted(Counter(reason for i in selected for reason in probes[i][name]).items()))
    if 2*len(selected)<len(indices) or len(distinct)<DISTINCT:
        reasons["inconclusive"]["insufficient_hf_coverage"] = 1
    return dict(n=len(indices),eligible=len(selected),distinct_eligible=len(distinct),
                weak_hf=len(indices)-len(selected),
                weak_signal=sum(probes[i]["signal"]<MIN_SIGNAL for i in indices),
                noisy_hf=sum(probes[i]["signal"]<NOISE*probes[i]["hf_jitter"] for i in indices),
                failed_requests=sum(bool(probes[i]["failures"]) for i in selected),
                uncertain_requests=sum(bool(probes[i]["inconclusive"]) for i in selected),
                worst_contrast_fraction=max((probes[i]["worst_contrast_fraction"] for i in selected),default=None),
                **reasons)


def audit(manifest,runs,*,manifest_sha256):
    """Validate strict input coverage; both original gate passes are mandatory."""
    check(digest(policy())==POLICY_SHA256,"supplementary policy changed")
    check(type(runs) is dict and set(runs)==set(RUNS),"expected both HF pairs and ten serving conditions")
    legacy = {}
    for suffix in ("","_repeat"):
        projection = {k:runs[k+suffix if k.startswith("hf_") else k] for k in old.RUNS}
        result = old.audit(manifest,projection,manifest_sha256=manifest_sha256)
        legacy["hf"+suffix] = {k:result[k] for k in ("status","failures","inconclusive","runs_sha256")}
    probes = [_probe(item,{k:runs[k][i]["logp"] for k in RUNS}) for i,item in enumerate(manifest)]
    groups = {role:_group(manifest,probes,[i for i,q in enumerate(manifest)
                                          if role=="all" or q["role"]==role])
              for role in (*old.ROLES,"all")}
    def issues(key):
        return ([name+"."+reason for name,result in legacy.items() for reason in result[key]]
                +[name+"."+reason for name,result in groups.items() for reason in result[key]])
    failures,uncertain = issues("failures"),issues("inconclusive")
    status = "fail" if failures else "inconclusive" if uncertain else "pass"
    return dict(status=status,passed=status=="pass",failures=failures,inconclusive=uncertain,
                manifest_sha256=manifest_sha256,runs_sha256=digest(runs),policy=policy(),
                policy_sha256=POLICY_SHA256,legacy=legacy,groups=groups)
