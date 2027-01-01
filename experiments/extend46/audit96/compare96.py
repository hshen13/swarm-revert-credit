"""Read-only verification of MuSiQue training counts across the three controls.

Run python -B -I -S audit96/compare96.py. Use --prior to check only seeds 1-4.
Use --pins SCAN_SHA PAIR_SHA RING_SHA COST_SHA to check downloaded hashes.
"""
from collections import Counter
from hashlib import sha256
from math import isclose, fsum
from pathlib import Path
import argparse
import json

ROOT = Path(__file__).resolve().parents[1]
SEALED = 'f87bc1d256660850df28ebf7ec442a266d3282cef9294f841316592ab6ee4bb6'
ARMS = {'S': 'ewr', 'MATCH': 'match', 'SHUFFLE': 'shuffle'}
PINS = {}
DIGESTS = {}


def read(name, pin=None):
    p = ROOT / name
    assert p.resolve(strict=True) == p and ROOT in p.parents, name
    data = p.read_bytes()
    digest = sha256(data).hexdigest()
    if name in PINS:
        assert digest == PINS[name], name
    if pin is not None:
        assert digest == pin, name
    if name not in PINS:
        DIGESTS[name] = digest
    return json.loads(data) if name.endswith('.json') else data


def check_steps(record, ring, receipt):
    """Compare counters from the two independent assignment reconstructions."""
    assert len(record['steps']) == len(ring['steps']) == 8
    total = Counter()
    for i, (step, replay) in enumerate(zip(record['steps'], ring['steps']), 1):
        prefix = 'results/clean_train/%s/update_%d' % (receipt['run'], i)
        assert step['summary'] == replay['summary'] == receipt['files'][prefix + '/summary.json']
        t, b = Counter(step['counts']), Counter(replay['counts'])
        assert 0 <= step['em'] <= 64 and t['rollouts'] == b['episodes'] == 64
        assert b['posts'] == t['posts'] == b['moved'] + b['singleton']
        assert t['empty'] == b['empty'] and t['same_signed_total'] == 64
        assert t['changed_by_shuffle'] == b['any_shift'] <= b['shifted'] == t['shifted']
        assert b['two_zero'] + b['equal_nonzero'] + b['unequal'] == b['shifted']
        assert b['flips'] == b['pos_neg'] + b['neg_pos'] <= b['shifted'] <= b['moved']
        assert b['alias_positive'] == t['hit_positive'] and b['alias_negative'] == t['hit_negative']
        assert b['alias'] == t['match_active_readers']
        assert b['nonzero_perm'] == b['nonzero'] == t['shuffle_active_readers'] == t['ewr_active_readers']
        assert isclose(b['square'], b['square_direct'] + b['square_delta'] + b['cross'],
                       rel_tol=1e-10, abs_tol=1e-10)
        for suffix in ('prompt', 'completion'):
            assert t['ewr_reader_' + suffix] == b[suffix]
            assert t['shuffle_reader_' + suffix] == b[suffix + '_perm']
        total.update(t)
    assert total == Counter(record['counts'])
    keys = set().union(*(x['counts'] for x in ring['steps']))
    assert keys == set(ring['counts'])
    for key in keys:
        pieces = [x['counts'].get(key, 0) for x in ring['steps']]
        assert fsum(pieces) == ring['counts'][key], key
    return total


def inspect(name, role, pair, ring, scan, shared, pin=None):
    row = scan['runs']['musique/' + name]
    r = read('evidence/fit50/verified/musique/' + name + '.json', row['receipt'])
    assert r['dataset'] == 'musique' and r['run'] == name and not r['review']
    assert r['sizes'] == sum(row['logical'].values()) and len(r['files']) == row['files'] == 58
    assert r['caps'] == [64, 32] and r['backend'] == 'trainer_union50'
    assert r['rollouts'] == 512 and r['optimizer_steps'] == 64
    src = read('evidence/audit62/cost-musique-' + name + '.json', pin)
    assert src['script'] == PINS['audit62/run_cost.py'] and list(src['runs']) == [name]
    assert src['runtime'] == r['runtime'] == pair['runtime'] == ring['runtime']
    cost = src['runs'][name]
    arm = name.split('-s')[0]
    a, b = pair['records'][arm], ring['runs'][name]
    assert a['receipt'] == b['receipt'] == cost['receipt'] == row['receipt']
    assert a['union'] == b['union'] == cost['first_union'] == r['union_sha256']
    first = a['steps'][0]
    fingerprint = [r['initial'], r['dev'], r['union_sha256'], first['em'], first['counts'],
                   first['calls'], b['steps'][0]['counts']]
    assert shared.setdefault('batch', fingerprint) == fingerprint, name
    counts = check_steps(a, b, r)
    t = cost['totals']
    assert t['policy_calls'] == sum(x['calls'] for x in a['steps'])
    assert t['train_em'] == sum(x['em'] for x in a['steps'])
    assert t['policy_trajectories'] == counts['rollouts'] == 512
    assert t['posts'] == counts['posts'] and t['optimizer_steps'] == 64
    assert t['questions'] == 128 and t['zero_gradient_steps'] == len(cost['zero_steps'])
    for suffix in ('prompt', 'completion'):
        expected = counts[role + '_reader_' + suffix] + counts['answer_' + suffix]
        assert expected == t['old_policy_' + suffix + '_tokens']
        assert 2 * expected == t['optimizer_' + suffix + '_tokens']
    return dict(rollouts=t['policy_trajectories'], correct=t['train_em'], first_correct=first['em'],
                policy=t['policy_input'] + t['policy_output'], teacher=t['teacher_padded_positions'],
                optimizer=t['optimizer_prompt_tokens'] + t['optimizer_completion_tokens'],
                zero_gradient=t['zero_gradient_steps'], optimizer_steps=t['optimizer_steps'])


def main(args):
    seal = read('audit95/evidence.sha256', SEALED)
    PINS.update((name, pin) for pin, name in
                (line.split('  ', 1) for line in seal.decode().splitlines()))
    for name in ('audit62/run_cost.py', 'audit80/paired80.py', 'audit81/reassign81.py',
                 'audit50/cost.py', 'audit61/groups8.py', 'audit71/storage71.py'):
        read(name)
    old = read('audit93/permutation.json')
    direct = read('audit95/direct.json')
    scan = read('evidence/audit95/files95.json')
    auth = read('evidence/audit93/reassign-musique-k4.json')
    scan_pin, pair_pin, ring_pin, cost_pin = args.pins or (None,)*4
    k = 4 if args.prior else 5
    if k == 5:
        ring_names = ['evidence/audit96/' + n for n in ('reassign-s5.json', 'reassign-musique-k5.json')]
        rings = [read(n, ring_pin) for n in ring_names if (ROOT/n).is_file()]
        assert rings and all(x == rings[0] for x in rings), ring_names
        new = rings[0]
        assert all(new[x] == auth[x] for x in ('protocol', 'script', 'runtime', 'groups'))
        assert set(new['runs']) - auth['runs'].keys() == {'MATCH-s5', 'SHUFFLE-s5'}
        assert all(new['runs'][name] == value for name, value in auth['runs'].items())
        auth = new
        nxt = read('evidence/audit96/files96.json', scan_pin)
        assert nxt['script'] == scan['script'] == PINS['audit71/storage71.py']
        assert all(nxt['runs'][n] == item for n, item in scan['runs'].items())
        assert 'musique/SHUFFLE-s5' in nxt['runs']
        scan = nxt
    assert auth['script'] == PINS['audit81/reassign81.py'] and auth['k'] == k
    assert auth['training_only'] and auth['groups'] == PINS['audit61/groups8.py']
    assert not any(name.startswith('hotpot/') for name in scan['runs'])
    assert len(auth['runs']) == 5 + 2*k
    data = {}
    for seed in range(1, k+1):
        records, shared = {}, {}
        for control, rounds in (('MATCH', [80,86,89,92,95]), ('SHUFFLE', [81,84,90,93,96])):
            filename = 'evidence/audit%d/paired-%s-s%d.json' % (rounds[seed-1], control, seed)
            rec = read(filename, pair_pin if rounds[seed-1] == 96 else None)
            assert rec['seed'] == seed and rec['control'] == control
            assert rec['training_only'] and rec['matched_first']
            assert rec['groups'] == auth['groups'] and rec['script'] == PINS['audit80/paired80.py']
            assert rec['cost'] == PINS['audit50/cost.py'] and set(rec['records']) == {'S', control}
            assert records.setdefault('S', rec)['records']['S'] == rec['records']['S']
            records[control] = rec
        row = {}
        for arm, role in ARMS.items():
            name = '%s-s%d' % (arm, seed)
            stats = inspect(name, role, records[arm], auth, scan, shared,
                            cost_pin if name == 'SHUFFLE-s5' else None)
            b = auth['runs'][name]['counts']
            if seed <= 4:
                assert all(old['records'][name][n] == v for n, v in b.items())
                for n in ('correct','optimizer','policy','zero_gradient'):
                    assert old['records'][name][n] == stats[n]
            if arm != 'SHUFFLE':
                d = direct['seeds'][str(seed)][arm]
                assert all(stats[n] == d[n] for n in stats if n != 'optimizer_steps')
            else:
                stats.update({n:b.get(n,0) for n in ('posts','moved','shifted','two_zero','equal_nonzero',
                             'unequal','any_shift','flips','support_change','alias_positive','alias_positive_perm',
                             'alias_negative','alias_negative_perm')})
            row[arm] = stats
        data[str(seed)] = row

    def pool(limit):
        totals = {arm: Counter() for arm in ARMS}
        for seed in range(1, limit+1):
            for arm in ARMS:
                totals[arm].update(data[str(seed)][arm])
        return totals

    prior = pool(4)
    assert [prior[a]['correct'] for a in ARMS] == [930, 933, 883]
    assert all(x['rollouts'] == 2048 for x in prior.values())
    assert [prior['SHUFFLE'][x] for x in ('shifted','two_zero','flips','any_shift')] == [8332,7251,3842,598]
    all_runs = pool(k)
    if k == 5:
        assert [all_runs[a]['correct'] for a in ('S','MATCH')] == [1154,1156]
        assert all(x['rollouts'] == 2560 for x in all_runs.values())
    return dict(training_only=True, paired_first_only=True, pooled=all_runs, seeds=data,
                vs_match=[x['S']['correct']-x['MATCH']['correct'] for x in data.values()],
                vs_shuffle=[x['S']['correct']-x['SHUFFLE']['correct'] for x in data.values()],
                sha256=DIGESTS, scope='Within SHUFFLE, shifted counts changed assignments and two_zero '
                'counts those with zero recursive increments on both posts. Later batches diverge. '
                'Policy counts sampled tokens, teacher padded positions, optimizer tokens across both passes.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument('--prior', action='store_true')
    opts.add_argument('--pins', nargs=4)
    print(json.dumps(main(parser.parse_args()), sort_keys=True, indent=2, allow_nan=False))
