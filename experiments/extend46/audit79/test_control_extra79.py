"""CPU tests. Only anonymous 2Wiki summaries and generated arithmetic fixtures."""
from copy import deepcopy
from itertools import product
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('extra', Path(__file__).with_name('control_extra79.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixture(arm):
    # Deliberately small, schematic aggregate. No real task, score or caller.
    n = {'MATCH':32, 'F-GS':128, 'F-GP':128}.get(arm, 48)
    c = dict(questions=16, all_zero_score=0, constant_score=0, posted=128,
             posted_nonzero=n, posted_negative=0 if arm == 'MATCH' else (64 if n == 128 else 16),
             unposted=896, unposted_nonzero=896 if arm == 'F-GS' else 0,
             unposted_negative=448 if arm == 'F-GS' else 0,
             answerer=64, answerer_nonzero=32, answerer_negative=24)
    a = dict(rollouts=64, action_seeds_checked=1088, correct=8, credited=8, answerers=64, posts=128, empty=0)
    if arm == 'MATCH':
        a.update(matching_posts=32, matching_rollouts=32)
    if arm == 'SHUFFLE':
        a.update(multisets_checked=64, permutable_rollouts=64, singleton_rollouts=0, shuffled_post_count=128,
                 unchanged_despite_move=64, changed_assignments=64, changed_rollouts=32)
    return c, a


def report(h):
    pair = dict(answerer=64, posted=128, unposted=896, unposted_changed=896,
                posted_changed=0, answerer_changed=0)
    aligned = dict.fromkeys(m.SAME, True)
    aligned.update(same_preassignment_S_credit_for_MATCH_and_SHUFFLE=True,
                   same_union='union', group_all_vs_posted=pair)
    data = dict(script=m.EIGHT, cost=m.COST, dataset='musique', seed=1, verifier=m.VER['musique'],
                groups=m.SIX, same_tasks_and_replicates=True, step_one=aligned,
                same_training_config_except_arm=True, backend='trainer_union50', runtime='runtime',
                binary_policy=False, initial=h.INITIAL, caps=[64,32], arms={})
    scan, records = {'runs':{}}, {'test':data}
    for a in h.MAIN + h.GROUP + h.ADDITIONAL:
        c, t = fixture(a)
        active = sum(c[r+'_nonzero'] for r in m.ROLES)*8
        cost = dict(questions=128, steps=8, policy_trajectories=512, optimizer_steps=64,
                    reader_calls=8192, posts=1024, answerer_calls=512, policy_calls=8704,
                    policy_input=870400, policy_output=17408, zero_gradient_steps=0,
                    old_policy_prompt_tokens=100*active, old_policy_completion_tokens=2*active,
                    optimizer_prompt_tokens=200*active, optimizer_completion_tokens=4*active)
        row = dict(steps=[], receipt=a, verification='verification', cost=cost, zero_gradient_steps=[],
                   counts={k:v*8 for k,v in c.items()}, audit={k:v*8 for k,v in t.items()})
        ref = dict(files={}, union_sha256='union', dataset='musique', run=a+'-s1', runtime='runtime',
                   caps=[64,32], rollouts=512, optimizer_steps=64, report='verification')
        for i in range(1,9):
            row['steps'].append(dict(summary=str(i), step=i, counts=deepcopy(c), audit=deepcopy(t)))
            ref['files'][f"results/clean_train/{a}-s1/update_{i}/summary.json"] = str(i)
        data['arms'][a] = row
        scan['runs']['musique/'+a+'-s1'] = dict(receipt=a)
        records[a] = ref
    return scan, records


class Exposure(unittest.TestCase):
    def test_wiki_three_seeds(self):
        o = m.audit()
        self.assertEqual((o['dataset'], len(o['per_seed']), len(o['by_arm'])), ('wiki',3,6))
        gs, gp = [o['by_arm'][k] for k in ('F-GS','F-GP')]
        self.assertEqual((gs['optimizer_output'],gp['optimizer_output']), (457642,165954))
        self.assertEqual((gs['nonzero_reader'],gs['unposted_nonzero'],gp['nonzero_reader']),
                         (20151,14695,6383))
        self.assertEqual([r['first']['extra_unposted'] for r in o['per_seed']], [615,608,622])
        self.assertTrue(all(v['optimizer_steps']==192 for v in o['by_arm'].values()))

    def test_provenance(self):
        with self.assertRaisesRegex(ValueError, 'digest'):
            m.pinned(m.J/'audit54/groups.py', '0'*64)
        with self.assertRaises(ValueError):
            m.audit((1,'0'*64))
        with self.assertRaises(ValueError):
            m.audit((6,'0'*64), [(79,'0'*64)])
        with self.assertRaises(ValueError):
            m.audit((1,'0'*64), [(78,m.helper().SCAN78)])

    def synthetic(self, change=None):
        h = m.helper()
        scan, records = report(h)
        if change:
            change(records['test'])
        with patch.object(m,'pinned',side_effect=lambda p,k:records[k]), patch.object(h,'decode',lambda b:b):
            return m.audit_seed(h,'musique',1,'test',scan)

    def test_synthetic_eight(self):
        r = self.synthetic()
        self.assertEqual(r['first']['extra_unposted'],896)
        self.assertEqual(r['arms']['SHUFFLE']['all_tied_cycles'],256)
        self.assertEqual(r['arms']['MATCH']['matching_rollouts'],256)

    def test_wrong_charge_still_twice(self):
        def alter(d):
            c = d['arms']['MATCH']['cost']
            # Old 2x check still passes, but these put less than one token on
            # each replayed action or each excluded action.
            c['old_policy_completion_tokens'] = amount
            c['optimizer_completion_tokens'] = 2*amount
        for amount in (511, 17408-8192+1, 33000):
            with self.subTest(amount=amount), self.assertRaisesRegex(ValueError,'token exposure'):
                self.synthetic(alter)

    def test_first_support_negative_and_zero(self):
        for kind in ('posted_negative','posted_nonzero'):
            def alter(d):
                a = d['arms']['SHUFFLE']
                a['steps'][0]['counts'][kind] += 1
                a['counts'][kind] += 1
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError,'first-step support'):
                self.synthetic(alter)

    def test_answer_and_post_bindings(self):
        def changed_answer(d):
            x = d['arms']['MATCH']
            x['steps'][0]['audit']['correct'] += 1
            x['audit']['correct'] += 1
        with self.assertRaisesRegex(ValueError,'first-step answers'):
            self.synthetic(changed_answer)
        def changed_sign(d):
            x = d['arms']['F-GP']
            x['steps'][0]['counts']['posted_negative'] += 1
            x['counts']['posted_negative'] += 1
        with self.assertRaisesRegex(ValueError,'first-step posts'):
            self.synthetic(changed_sign)
        def stale(d):
            d['arms']['F-GS']['steps'][1]['summary'] = '1'
        with self.assertRaisesRegex(ValueError,'update digest'):
            self.synthetic(stale)

    def test_impossible_match_support(self):
        for k,v in [('posted_negative',1),('posted_nonzero',33),('constant_score',10),
                    ('answerer_nonzero',33),('posted_nonzero',True)]:
            c,a = fixture('MATCH')
            c[k] = v
            with self.subTest(key=k), self.assertRaisesRegex(ValueError,'MATCH coverage'):
                m.arm_checks('MATCH', c, a)

    def test_impossible_empty_group(self):
        def alter(d):
            x = d['arms']['F-GS']
            for c in (x['counts'],x['steps'][1]['counts']):
                c.update(constant_score=1,all_zero_score=1)
        with self.assertRaisesRegex(ValueError,'zero group'):
            self.synthetic(alter)

    def test_shuffle_support_bound(self):
        for bad in [dict(changed_assignments=63, unchanged_despite_move=65),
                    dict(changed_assignments=66, unchanged_despite_move=62),
                    dict(changed_assignments=1, unchanged_despite_move=127, changed_rollouts=1),
                    dict(changed_rollouts=0), dict(singleton_rollouts=1),
                    dict(shuffled_post_count=129), dict(changed_rollouts=True), dict(multisets_checked=63)]:
            c,a = fixture('SHUFFLE')
            a.update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                m.arm_checks('SHUFFLE', c, a)
        c,a = fixture('SHUFFLE')
        c['posted_nonzero'] = 31
        with self.assertRaisesRegex(ValueError,'effective changes'):
            m.arm_checks('SHUFFLE', c, a)

    def test_all_small_cycles(self):
        checked = 0
        # Renumber by hash rank. Enumerate every ternary labelling on cycles
        # of length 0..7, including empty/singleton and ties. Other boards empty.
        for n in range(8):
            for values in product((-1,0,1), repeat=n):
                changes = sum(a != b for a,b in zip(values, values[1:]+values[:1]))
                moved = n if n >= 2 else 0
                c,a = fixture('SHUFFLE')
                c.update(posted=n,unposted=1024-n,posted_nonzero=n-values.count(0),
                         posted_negative=values.count(-1))
                a.update(posts=n, empty=64-int(n>0), credited=0, singleton_rollouts=int(n==1),
                         permutable_rollouts=int(n>=2), shuffled_post_count=moved,
                         changed_assignments=changes, changed_rollouts=int(changes>0),
                         unchanged_despite_move=moved-changes)
                m.arm_checks('SHUFFLE', c, a)
                checked += 1
        self.assertEqual(checked, 3280)


if __name__ == '__main__':
    unittest.main()
