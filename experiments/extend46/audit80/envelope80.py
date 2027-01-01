"""Finite counts on sealed MuSiQue training posts. Run python -B audit80/envelope80.py
optionally followed by one anonymous exact-count JSON to cross-check against bounds.
No inference, private inputs, observations inferred from probabilities or file writes.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PIN = '96e95ea65b387d2559ba310f36e7928c80d773695bf533d4043ef04f7847792c'
RUNTIME = '8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9'
NAMES = ('S_vs_FCS', 'RD_vs_R0', 'interaction')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def counts(*a):
    require(all(type(i) is int and i >= 0 for i in a), 'invalid count')


def manifest():
    data = (ROOT/'audit79/evidence.sha256').read_bytes()
    require(sha256(data).hexdigest() == PIN, 'archive anchor')
    return {p: h for h, p in (line.split('  ', 1) for line in data.decode().splitlines())}


def load(pins, path):
    data = (ROOT/path).read_bytes()
    require(sha256(data).hexdigest() == pins[path], path)
    return json.loads(data)


def intersection(x, y, i, capacity, lx, ly):
    """Only exact nonzero effects, not threshold counts. I = Y - X.
    Symmetric difference is inside supp(I), itself inside the union.
    Episodes in X but not Y also cost at least one X-only post each.
    """
    counts(x, y, i, capacity, lx, ly)
    require(lx <= x and ly <= y and bool(x) == bool(lx) and bool(y) == bool(ly), 'episodes')
    lo = max(0, (x+y-i+1)//2, x+y-capacity)
    hi = min(x-max(lx-ly, 0), y-max(ly-lx, 0), x+y-i)
    require(lo <= hi, 'inconsistent support')
    return lo, hi


def bounds(x, l, bonus, b, p, off, uncovered, switches, matches=None):
    """B covered episodes and P posts on them, L episodes with at least one X.
    D is the board minus the root. On nonbinary MuSiQue its gate is off iff
    D has no matched value. All four gates off implies this, so at least
    max(0,off-uncovered) covered episodes have exactly one matching post.
    They are distinct since two different removals cannot both erase the
    final match. X cannot change for that one match since H is a subset of D.
    There are exactly uncovered + singleton D-off roots. Every D-off not
    counted in off must have a readmission gate switch, so the singleton
    count is also bounded above by off + switches - uncovered.

    Conditional on M matches, E=M-B counts excess matches. On a board with
    m>=2 matches, changed hits <= m-1 plus a bonus of at most one if there
    are at least two changed roots. Per update at most min(L,X-L) boards
    can earn this bonus. Each bonus requires an excess match. These are
    necessary conditions, not an assertion that every endpoint is attainable.
    """
    counts(x, l, bonus, b, p, off, uncovered, switches)
    single = max(0, off-uncovered)
    multiple_min = max(0, b+uncovered-off-switches)
    require(bool(b) == bool(p) and b+multiple_min <= p and x <= p and single+multiple_min <= b and l <= b and
            off+switches <= p+uncovered and
            bool(l) == bool(x) and bonus <= min(l, x-l), 'coverage bounds')
    multiple_max = b-single
    lo, hi = max(0, l-multiple_max), min(x, p-b-multiple_min)
    if matches is not None:
        counts(matches)
        require(b+multiple_min <= matches <= p and (matches == b or multiple_max), 'MATCH support')
        excess = matches-b
        lo = max(lo, x-excess-min(excess, bonus), l-excess)
        hi = min(hi, p-matches)
    require(lo <= hi, 'empty interval')
    return dict(single_min=single, multi_min=multiple_min, multi_max=multiple_max,
                matches_min=b+multiple_min,
                nonmatch_min=lo, nonmatch_max=hi)


def run(pins, gate, arm, seed, mask, ledger, exact):
    head = f'{arm}-s{seed}'
    pair = 'direct' if arm in ('F-CS','S') else 'readmit'
    sf = load(pins, f'evidence/audit55/surface-musique-s{seed}-{pair}.json')
    sg = load(pins, f'evidence/audit62/signal-musique-{head}.json')
    require(sf['dataset'] == sg['dataset'] == 'musique' and sg['training_only'] is True
            and sg['head'] == head and sf['runtime'] == sg['runtime'] == RUNTIME, head)
    require(sf['verifier'] == gate['verifier'] and sf['script'] == pins['audit55/surface.py']
            and sg['script'] == pins['audit62/credit_signal.py'], 'source')
    surf = sf['runs'][head]
    g = gate['runs'][head]
    require(surf['receipt'] == mask['receipt'] == g['receipt'] == sg['receipt']
            == pins[f'evidence/fit50/verified/musique/{head}.json'], 'receipt')
    total = Counter()
    for j, (row, ref, shadow) in enumerate(zip(surf['steps'], sg['steps'], g['shadows'], strict=True), 1):
        path = f'evidence/audit50/shadow-musique-{head}-{j}.json'
        sh = load(pins, path)
        require(sh['training_only'] is True and sh['dataset'] == 'musique' and sh['head'] == head
                and sh['step'] == row['step'] == ref['step'] == j and sh['runtime'] == RUNTIME
                and sh['source'] == ref['summary'] == row['summary']
                and sh['union_sha256'] == ref['union_sha256'] and pins[path] == ref['shadow'] == shadow
                and sh['script'] == pins['audit50/shadow.py'], 'update links')
        a, n = (row['stats'][k] for k in ('alias_present', 'no_alias'))
        ca, cn = a.get('cascades',0), n.get('cascades',0)
        require(a['rollouts'] + n['rollouts'] == 64 and a['roots'] + n['roots'] == sh['counts']['roots']
                and ca+cn == sh['counts']['hard_cascades']
                and not n.get('hard_admitted_alias',0) and not n.get('repaired_admitted_alias',0),
                'cascade coverage')
        cx, cy, ci = (sh['contrasts'][name] for name in NAMES)
        x, y, i = (q['changed'] for q in (cx, cy, ci))
        l, r = cx['affected_rollouts'], cy['affected_rollouts']
        require(max(l,r) <= a.get('episodes_cascades',0), 'covered episodes')
        lo, hi = intersection(x, y, i, ca, l, r)
        total.update(posts=a['roots']+n['roots'], covered=a['rollouts'], covered_posts=a['roots'],
                     uncovered_posts=n['roots'], hard=ca+cn, covered_hard=ca, x=x, y=y, i=i,
                     x_episodes=l, bonus_max=min(l,x-l), both_min=lo, both_max=hi)
    t = dict(total)
    require(len(sg['steps']) == 8 and ledger['posts'] == t['posts'] and ledger['with_alias'] == t['covered']
            and mask['groups']['alias_present']['posts'] == t['covered_posts']
            and mask['groups']['no_alias']['posts'] == t['uncovered_posts'], 'ledger')
    strata = sg['strata']
    all_counts = strata['all']['counts']
    require(t['posts'] == all_counts['roots'] == g['summary']['roots']
            and t['hard'] == strata['cascade']['counts']['roots'] == g['summary']['hard']
            and t['x_episodes'] == strata['all']['contrasts'][NAMES[0]]['affected_rollouts'], 'totals')
    for k, name in zip(('x','y','i'), NAMES):
        require(t[k] == all_counts[name+'_changed'] == g['summary'][name]['observed']['changed'], name)
    # No contrast can be nonzero if all four eligibility masks are off.
    # On full rescue RD == R0 so any changed X there is X-only.
    t['off'] = all_counts['all_gates_off']
    t['readmit_switches'] = all_counts['readmission_gate_change']
    t['cascade_off'] = strata['cascade']['counts']['all_gates_off']
    full = strata['full_rescue']['counts']
    require(full.get('RD_vs_R0_changed',0) == 0, 'full rescue')
    t['both_min'] = max(t['both_min'], t['x']+t['y']-t['hard']+t['cascade_off'])
    t['both_max'] = min(t['both_max'], t['x']-full.get('S_vs_FCS_changed',0))
    require(t['both_min'] <= t['both_max'], 'cascade support')
    args = (t['x'], t['x_episodes'], t['bonus_max'], t['covered'], t['covered_posts'],
            t['off'], t['uncovered_posts'], t['readmit_switches'])
    t.update(bounds(*args))
    if exact is not None:
        m, hit, other = (exact[k] for k in ('matching_posts','changed_hits','changed_others'))
        counts(m, hit, other)
        v = bounds(*args, matches=m)
        require(hit+other == t['x'] and v['nonmatch_min'] <= other <= v['nonmatch_max'], 'post count '+head)
        t.update(matching_posts=m, changed_hits=hit, changed_others=other,
                 conditional_min=v['nonmatch_min'], conditional_max=v['nonmatch_max'])
    t['both_nonmatch_min'] = max(0, t['both_min'] - t['x'] + t['nonmatch_min'])
    return t


def report(candidate=None):
    pins = manifest()
    gate = load(pins, 'evidence/audit79/gate-musique-through-s5.json')
    ledger = load(pins, 'audit79/ledger.json')
    require(gate['binary_questions'] == 0 and gate['runtime'] == RUNTIME and
            gate['training_only'] is True and gate['dataset'] == 'musique', 'gate')
    if candidate is not None:
        require(isinstance(candidate,dict) and candidate.get('dataset','musique') == 'musique'
                and candidate.get('training_only',True) is True, 'candidate scope')
        entries = candidate.get('runs')
        require(isinstance(entries,dict) and set(entries) == set(gate['runs']), 'run roster')
    else:
        entries = None
    runs = {}
    for seed in range(1,6):
        mask = load(pins, f'evidence/audit65/mask-musique-s{seed}.json')
        for arm in ('F-CS','S','R0','RD'):
            head = f'{arm}-s{seed}'
            row = None if entries is None else entries[head]
            require(entries is None or isinstance(row,dict), 'exact row')
            runs[head] = run(pins,gate,arm,seed,mask['runs'][arm],
                             ledger['by_seed'][str(seed)]['arms'][arm],row)
    require(set(runs) == set(gate['runs']), 'roster')
    return dict(training_only=True, dataset='musique', archive=PIN,
                scope='Counts on all training posts, including repeated initial batches. X=S-F-CS, Y=RD-R0, '
                      'I=Y-X. Exact nonzero credit differences. Both means X and Y change on one post. '
                      'Nonmatch refers to X and normalized value vs any answer alias. Assumes the teacher '
                      'groups preserve all aliases under MATCH normalization. Optional exact counts are '
                      'checked for consistency only. No answer performance inference.',
                exact_checked=entries is not None, runs=runs,
                total={k:sum(d[k] for d in runs.values()) for k in next(iter(runs.values()))})


if __name__ == '__main__':
    require(len(sys.argv) in (1,2), 'usage: envelope80.py [anonymous-counts.json]')
    raw = Path(sys.argv[1]).read_bytes() if len(sys.argv)==2 else None
    answer = report(None if raw is None else json.loads(raw))
    if raw is not None:
        require(answer['exact_checked'], 'missing count file content')
        answer['checked_sha256'] = sha256(raw).hexdigest()
    print(json.dumps(answer,sort_keys=True,indent=2,allow_nan=False))
