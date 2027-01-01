"""Check active training exposure in receipt-bound anonymous fit50 reports.

Run under Python 3.10+ with -B -I -S. No trajectory, label, policy or network.
No flags: 2Wiki, all three pinned six-arm training reports.
--scan N PIN --musique K PIN: one accepted eight-arm MuSiQue report, seed K.
The report digest must come from the worker independently of the local copy.
The receipt snapshot must cover all eight arms. Histograms give necessary
conditions, never proof of per-action assignment. Retain groups8.py on worker.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

J = Path(__file__).resolve().parents[1]
E = J / 'evidence'
CTRL = 'e7a26e7473e8e0f865bcaa1a441dd7f6da49eb6cace77a38cc4947b80a1b7b98'
SIX = '949ccc369e437dc6c9b7d3a48fbc44c94de2b8a342ca7446eb262f5b7df227a8'
EIGHT = 'c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
COST = '87c3e70b545a095a52c560276076cab67e649d150974aab5d9bfa38d76143f96'
WIKI = ('05d5a18925fb62a31d3bc832f0305d060c65b33752391c9f14608dc6076df796',
        '22beecdb601b745d7e438a6051f619d88acf62ece52498b3bfda776e5a04d57f',
        '34bae09230fff2df1f8d74877656beb2098508643205d4985af97d893d825779')
VER = {'wiki':'de01b5bf37744743818f2f0a475b13e3372d3417ed3d9c55ae921cc4bafcdc35',
       'musique':'14b9af506c94ad5af5a9c50c36c3a9b6a20d9963fa7c442212f44a08f8712810'}
ROLES = ('posted', 'unposted', 'answerer')
SAME = ('same_boards', 'same_answers_credit', 'same_factual', 'same_sampled_actions')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def pinned(p, h):
    check(p.resolve(strict=True) == p and J in p.parents, 'noncanonical source')
    data = p.read_bytes()
    check(sha256(data).hexdigest() == h, 'digest mismatch')
    return data


def helper():
    p = J / 'audit78/control78.py'
    env = {'__name__': 'control78', '__file__': str(p)}
    exec(compile(pinned(p, CTRL), str(p), 'exec'), env)
    pinned(J / 'audit54/groups.py', SIX)
    pinned(J / 'audit61/groups8.py', EIGHT)
    pinned(J / 'audit50/cost.py', COST)
    return SimpleNamespace(**env)


def count(d, name):
    n = d[name]
    check(type(n) is int and n >= 0, 'nonintegral count')
    return n


def arm_checks(arm, c, a):
    """One 16-question update of groups8. No estimates of held-out answers."""
    check(all(type(n) is int and n >= 0 for n in a.values()), 'invalid control audit')
    n, posts = a['rollouts'], a['posts']
    check(n == 64 and posts == c['posted'] and c['answerer'] == a['answerers']
          and a['action_seeds_checked'] == sum(c[r] for r in ROLES)
          and a['credited'] <= a['correct'] <= n
          and a['credited'] <= n - a['empty'] <= posts <= 64*(n - a['empty']),
          'wrong per-update inventory')
    nz = c['posted_nonzero']
    if arm == 'MATCH':
        # Nonbinary MuSiQue: a positive factual score requires at least one
        # accepted alias. A match can still have zero weight in teacher scoring.
        hits = a['matching_rollouts']
        positive_floor = 4*(c['constant_score'] - c['all_zero_score']) + c['questions'] - c['constant_score']
        check(c['posted_negative'] == 0 and nz == a['matching_posts']
              and max(a['credited'], c['answerer_nonzero'], positive_floor) <= hits
              <= min(n - a['empty'], nz)
              and nz <= min(64*hits, posts - (n - a['empty'] - hits)),
              'MATCH coverage or support')
    if arm == 'SHUFFLE':
        m, f = a['permutable_rollouts'], a['singleton_rollouts']
        p, u = a['shuffled_post_count'], a['unchanged_despite_move']
        b, z = a['changed_rollouts'], a['changed_assignments']
        check(a['multisets_checked'] == n and n == m + f + a['empty'] and posts == p + f and 2*m <= p <= 64*m
              and z + u == p, 'SHUFFLE partition')
        # A cycle cannot change just one scalar. Each changed position has
        # nonzero source, nonzero destination, or both. Unchanged cycles still
        # consume >=2 moved positions. More zero posts cannot create changes.
        check(b <= m and 2*b <= z <= min(64*b, p - 2*(m-b), 2*nz),
              'SHUFFLE effective changes')


def first_checks(first, pair, audit=None):
    """Only step one has identical sampled trajectories and teacher scores."""
    check(all(type(n) is int and n >= 0 for n in pair.values()), 'invalid pairing')
    def common(c):
        return {k:v for k,v in c.items() if not k.startswith(('posted_', 'unposted_'))}
    ref = first['S']
    check(all(common(c) == common(ref) for c in first.values()), 'first-step inventory')
    check(all(pair[r] == ref[r] for r in ROLES) and
          pair['answerer_changed'] == pair['posted_changed'] == 0 and
          pair['unposted_changed'] == first['F-GS']['unposted_nonzero'],
          'group first-step exposure')
    for k in ('posted_nonzero', 'posted_negative'):
        check(first['F-GS'][k] == first['F-GP'][k], 'group first-step posts')
        if 'SHUFFLE' in first:
            check(first['SHUFFLE'][k] == ref[k], 'SHUFFLE first-step support')
    if 'MATCH' in first:
        check(audit is not None and set(audit) == set(first), 'missing first-step audit')
        ref_a = audit['MATCH']
        check(all(all(a[k] == ref_a[k] for k in ('correct','credited','empty')) for a in audit.values()),
              'shared first-step answers')
        # With no accepted matching alias, deleting existing posts cannot
        # switch the alias gate on. Do not apply this bound to readmissions.
        m = ref_a['matching_rollouts']
        limit = min(64*m, ref['posted'] - (64 - ref_a['empty'] - m))
        check(max(first[k]['posted_nonzero'] for k in ('S', 'F-CS')) <= limit,
              'first-step alias gate')
    return dict(extra_unposted=pair['unposted_changed'], unposted=pair['unposted'],
                group_posted_active=first['F-GP']['posted_nonzero'],
                common_answerer_active=ref['answerer_nonzero'])


def replay(c, cost, caps):
    """Both the active calls AND their complement must fit the policy budget."""
    r = c['posted_nonzero'] + c['unposted_nonzero']
    b = c['answerer_nonzero']
    rn, bn = cost['reader_calls'], cost['answerer_calls']
    check(rn == c['posted'] + c['unposted'] and bn == c['answerer']
          and c['posted'] == cost['posts'] and rn + bn == cost['policy_calls']
          and b <= 512 and min(rn - r, bn - b) >= 0, 'call inventory')
    p, q = caps
    old_in = cost['old_policy_prompt_tokens']
    old_out = cost['old_policy_completion_tokens']
    check((cost['optimizer_prompt_tokens'], cost['optimizer_completion_tokens'])
          == (2 * old_in, 2 * old_out), 'two optimizer epochs')
    check(r+b <= old_out <= r*p + b*q and
          rn+bn-r-b <= cost['policy_output'] - old_out <= (rn-r)*p + (bn-b)*q,
          'token exposure incompatible with action support')
    check(0 <= old_in <= cost['policy_input'] and
          (r+b or not old_in) and (rn+bn-r-b or old_in == cost['policy_input']),
          'prompt exposure')
    return dict(nonzero_reader=r, nonzero_answerer=b, active_actions=r+b,
                active_action_visits=2*(r+b), unposted_nonzero=c['unposted_nonzero'],
                policy_input=cost['policy_input'], policy_output=cost['policy_output'],
                optimizer_input=2*old_in, optimizer_output=2*old_out,
                optimizer_steps=cost['optimizer_steps'], zero_gradient_steps=cost['zero_gradient_steps'])


def per_arm(arm, ds, row, receipt):
    total, audits = Counter(), Counter()
    check(len(row['steps']) == 8 and type(row['steps']) is list, 'step count')
    for i, s in enumerate(row['steps'], 1):
        key = f"results/clean_train/{receipt['run']}/update_{i}/summary.json"
        check(count(s, 'step') == i and s['summary'] == receipt['files'][key], 'update digest')
        c = s['counts']
        check(all(type(n) is int and n >= 0 for n in c.values()) and
              c['questions'] == 16 and c['all_zero_score'] <= c['constant_score'] <= 16
              and 64 <= c['answerer'] <= 192 and c['answerer_nonzero'] <= 64
              and 1024 <= c['unposted'] + c['posted'] <= 4096
              and all(c[r+'_negative'] <= c[r+'_nonzero'] <= c[r] for r in ROLES)
              and (arm == 'F-GS' or c['unposted_nonzero'] == 0), 'invalid action histogram')
        if arm in ('F-GS','F-GP'):
            # Every all-zero group has at least 4 x 16 inactive readers.
            # Do not assume a nonzero constant leads to exact floating-point
            # cancellation after averaging the other three scores.
            check(c['posted'] + c['unposted'] - c['posted_nonzero'] - c['unposted_nonzero']
                  >= 64*c['all_zero_score'], 'impossible zero group')
        total.update(c)
        if ds == 'musique':
            arm_checks(arm, c, s['audit'])
            audits.update(s['audit'])
    check(dict(total) == row['counts'] and all(type(n) is int for n in row['counts'].values()),
          'role aggregation')
    if ds == 'musique':
        check(dict(audits) == row['audit'] and all(type(n) is int for n in row['audit'].values())
              and row['verification'] == receipt['report'], 'control aggregation')
    cost = row['cost']
    for k in ('steps questions optimizer_steps policy_trajectories reader_calls answerer_calls '
              'posts policy_calls policy_input policy_output zero_gradient_steps '
              'old_policy_prompt_tokens old_policy_completion_tokens '
              'optimizer_prompt_tokens optimizer_completion_tokens').split():
        count(cost, k)
    check(cost['questions'] == 128 and cost['steps'] == 8
          and cost['policy_trajectories'] == receipt['rollouts'] == 512
          and cost['optimizer_steps'] == receipt['optimizer_steps'] == 64
          and cost['zero_gradient_steps'] == len(row['zero_gradient_steps']) <= 64,
          'training budget')
    result = replay(total, cost, receipt['caps'])
    if arm == 'MATCH':
        result.update({k:audits[k] for k in ('matching_posts','matching_rollouts')})
    if arm == 'SHUFFLE':
        result.update({k:audits[k] for k in ('shuffled_post_count','changed_assignments',
                                           'permutable_rollouts','changed_rollouts')})
        result['all_tied_cycles'] = audits['permutable_rollouts'] - audits['changed_rollouts']
    return result


def audit_seed(h, ds, k, report, scan):
    if ds == 'wiki':
        p = E / f'audit54/groups-wiki-s{k}.json'
        check(report == WIKI[k-1], 'unregistered wiki report')
    else:
        p = E / f'audit61/groups8-musique-s{k}.json'
    data = h.decode(pinned(p, report))
    arms = h.MAIN + h.GROUP + (h.ADDITIONAL if ds == 'musique' else ())
    t = data['step_one']
    check(data['script'] == (SIX if ds == 'wiki' else EIGHT) and data['cost'] == COST
          and data['dataset'] == ds and count(data, 'seed') == k and data['verifier'] == VER[ds]
          and data['same_tasks_and_replicates'] is True and all(t[f] is True for f in SAME)
          and set(data['arms']) == set(arms), 'group report')
    if ds == 'musique':
        check(data['groups'] == SIX and data['same_training_config_except_arm'] is True
              and t['same_preassignment_S_credit_for_MATCH_and_SHUFFLE'] is True
              and data['backend'] == 'trainer_union50' and data['binary_policy'] is False
              and data['initial'] == h.INITIAL and data['caps'] == [64,32], 'MuSiQue controls')
    results, first = {}, {}
    for arm in arms:
        row = data['arms'][arm]
        key = f'{ds}/{arm}-s{k}'
        pin = scan['runs'][key]['receipt']
        check(row['receipt'] == pin, 'wrong receipt')
        ref = h.decode(pinned(E / f'fit50/verified/{key}.json', pin))
        check(ref['union_sha256'] == t['same_union'] and ref['runtime'] == data['runtime']
              and ref['dataset'] + '/' + ref['run'] == key, 'receipt or union')
        results[arm] = per_arm(arm, ds, row, ref)
        first[arm] = row['steps'][0]['counts']
    head = {a:r['steps'][0]['audit'] for a,r in data['arms'].items()} if ds == 'musique' else None
    return dict(seed=k, report=report, first=first_checks(first, t['group_all_vs_posted'], head), arms=results)


def audit(musique=None, scans=()):
    h = helper()
    if musique is not None:
        seed, report = musique
        seed = int(seed)
        check(1 <= seed <= 5 and h.s.valid_hash(report) and scans, 'need independent scan and report')
        ds, jobs = 'musique', [(seed, report)]
    else:
        check(not scans, 'wiki uses frozen scan')
        ds, jobs = 'wiki', enumerate(WIKI, 1)
    status = h.audit(scans)
    if ds == 'musique':
        check(seed in status['ready_for_groups8'], 'incomplete eight-arm seed')
    n, pin = status['scan'], status['scan_sha256']
    scan = h.decode(pinned(E / f'audit{n}/files{n}.json', pin))
    rows = [audit_seed(h, ds, k, digest, scan) for k,digest in jobs]
    by_arm = {}
    for a in rows[0]['arms']:
        merged = Counter()
        for r in rows:
            merged.update(r['arms'][a])
        by_arm[a] = dict(merged)
    return dict(dataset=ds, scan=n, scan_sha256=pin, training_only=True, per_seed=rows, by_arm=by_arm,
                scope='Necessary aggregate checks on accepted training summaries. Unpadded token counts. '
                      'Only first updates align sampled actions. No new evaluation, labels or model calls.')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--scan', nargs=2, action='append', default=[], metavar=('N','SHA256'))
    parser.add_argument('--musique', nargs=2, metavar=('K','SHA256'))
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.musique, args.scan), sort_keys=True, allow_nan=False))
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, OSError) as exc:
        print('Audit failed:', type(exc).__name__, str(exc) if type(exc) is ValueError else '', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
