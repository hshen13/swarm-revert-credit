"""Anonymous s3 fixtures and negative controls, no access to private samples."""
from copy import deepcopy
import unittest
if __package__:
    from . import delta75 as d
else:
    import delta75 as d


class TestDelta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs,cls.pins=d.load(3)

    def test_increment_against_prior_margins(self):
        # Algebraic fixture only. Treat the entire archived prefix as one
        # additional block, preserving all path and credit margins and the
        # original union sizes. No new seed or model output is simulated.
        def zero(a):
            if isinstance(a,dict):return {k:zero(v) for k,v in a.items()}
            return 0
        prev,now=deepcopy(self.docs),deepcopy(self.docs)
        for a,b in zip(prev,now):
            a['seeds']=[]
            a['runs']={}
            for name in ('common_once','all','first_only'):
                if name in a:a[name]=zero(a[name])
        g,c,t,p=now
        g['seeds']=[dict(once=g['common_once']['all'])]
        c['seeds']=[dict(once=c['common_once'])]
        t['seeds']=[t['common_once']]
        p['seeds']=[p['all']]
        result=d.addition(prev,now)
        self.assertEqual(result['path_counts']['posts'],60615)
        self.assertEqual(result['conditional']['deep'][d.I]['changed'],5)
        self.assertEqual(result['conditional']['rescued'][d.I]['affected_question_bounds'],[2,2])
        self.assertEqual(result['contrasts'][d.X]['fixed']['changed'],1133)
        p['first_only']['counts']['posts']+=1
        with self.assertRaises(ValueError):d.addition(prev,now)

    def test_historical_bounds(self):
        # Against observed question-level maxima and exact leave-one extrema,
        # computed privately in audit73 and provided as anonymous aggregates.
        pooled={}
        stats=d.verify(self.docs,3,pooled)
        d.check_historical(stats,pooled)
        self.assertEqual(pooled[d.I]['affected_questions'],27)
        self.assertEqual([r[d.I]['affected_questions'] for r in stats],[12,21,15])

    def test_distinct_support(self):
        self.assertEqual(d.bounds(20,23,7),[3,7])
        self.assertEqual(d.bounds(20,20,2),[1,2])
        self.assertEqual(d.bounds(20,20,0),[0,0])
        self.assertEqual(d.check_questions(20,23,5,7)['also_seen_before'],2)
        for args in [(20,19,2),(20,24,3),(0,0,1),(128,129,17)]:
            with self.assertRaises(ValueError):d.bounds(*args)
        with self.assertRaises(ValueError):d.check_questions(20,23,2,7)

    def test_no_question_subtraction(self):
        x=dict(roots=3,questions={'a':2},sum_signed=.8,affected_questions=1)
        y=dict(roots=4,questions={'a':3},sum_signed=.4,affected_questions=1)
        self.assertEqual(d.difference(y,x),dict(roots=1,sum_signed=-.4))
        with self.assertRaises(ValueError):d.difference(x,y)

    def test_prior_frozen(self):
        x=deepcopy(self.docs)
        for a in x:a['seeds'].append(deepcopy(a['seeds'][-1]))
        d.prefix(self.docs,x)
        x[0]['seeds'][1]['first']['roots']+=1
        with self.assertRaises(ValueError):d.prefix(self.docs,x)
        x[0]['seeds'][1]['first']['roots']-=1
        x[2]['runs']['R0-s2']['pin']='0'*64
        with self.assertRaises(ValueError):d.prefix(self.docs,x)

    def test_first_duplicate_weight(self):
        x=deepcopy(self.docs)
        x[0]['seeds'][0]['once']['roots']+=1
        with self.assertRaises(ValueError):d.verify(x,3)

    def test_trainer_disagreement(self):
        x=deepcopy(self.docs)
        x[2]['seeds'][0][d.Y]['no_gate']['sum_abs']+=.01
        with self.assertRaises(ValueError):d.verify(x,3)

    def test_unchanged_cues_disallow_switch(self):
        g,c=deepcopy(self.docs[:2])
        a=g['seeds'][0]['once']
        b=c['seeds'][0]['once']
        z=b[d.X]['span']
        d.ledger(a,b)
        z['fixed']['switch']+=1
        z['changed']['switch']-=1
        with self.assertRaises(ValueError):d.ledger(a,b)

    def test_path_drift(self):
        g,c,t,p=deepcopy(self.docs)
        a,b=g['common_once']['all'],c['common_once']
        q=p['common_once']
        d.ledger(a,b,t['common_once'],q)
        q['counts']['rescued_pairs']+=1
        with self.assertRaises(ValueError):d.ledger(a,b,t['common_once'],q)

    def test_known_mass(self):
        # Two questions in one block have contributions +4 and -1.
        # A third question in a second block contributes +2.
        def row(n,a,b):
            return [dict(affected_questions=n,changed=n,sum_abs=a,sum_signed=b)]
        seq=[row(2,5,3),row(1,2,2)]+[row(0,0,0) for _ in range(6)]
        metric=dict(sum_abs=7,sum_signed=5)
        result=d.concentration(seq,3,metric)
        lo,hi=result['max_abs_question_share_bounds']
        self.assertTrue(lo<=4/7<=hi)
        self.assertEqual(result['leave_one_signed_envelope'],[1,6])
        self.assertEqual(result['leave_one_block_signed_range'],[2,5])
        for q in [1,2,4]:
            with self.assertRaises(ValueError):d.concentration(seq,q,metric)

    def test_empty_concentration(self):
        m=dict(sum_abs=0,sum_signed=0)
        self.assertIsNone(d.concentration([[dict(m,affected_questions=0,changed=0)]]*8,0,m)['max_abs_question_share_bounds'])

    def test_digest(self):
        with self.assertRaises(ValueError):d.read('audit74/gate-musique-through-s3.json','0'*64)


if __name__=='__main__':unittest.main()
