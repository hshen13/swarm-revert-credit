"""Negative controls use in-memory copies only. Never touch archived measurements."""
import unittest
from unittest.mock import patch
import verify68 as v

class Checks(unittest.TestCase):
    def test_baseline(self):
        self.assertEqual(v.attest(1)['totals']['rollouts'],2048)

    def test_inputs(self):
        with patch.object(v,'pin',side_effect=RuntimeError('unexpected read')):
            for i in range(1,6):
                plan=v.verify(i,preflight=True)
                self.assertIn(plan['status'],('files_present_only','incomplete'))
                filenames={p.name for p in v.inventory(i)}
                self.assertIn('report-musique-s%d.json'%i,filenames)
                self.assertIn('overlap-musique-4-s%d.json'%i,filenames)
                self.assertIn('cost-musique-2-s1.json' if i==1 else 'cost-musique-R0-s%d.json'%i,filenames)
        for invalid in (0,6,-1,False,None):
            with self.assertRaises(ValueError):v.inventory(invalid)
        with self.assertRaises(AssertionError):v.unique([('seed',1),('seed',2)])
        with self.assertRaises(ValueError):v.reject(None)

    def test_missing_performs_no_run(self):
        fake=v.J/'audit68'/'absent.fixture'
        self.assertFalse(fake.exists())
        with patch.object(v,'inventory',return_value={fake}),patch.object(v,'run',side_effect=RuntimeError('unexpected execution')):
            self.assertEqual(v.verify(1),dict(seed=1,status='incomplete',missing=['audit68/absent.fixture']))

    def test_detect(self):
        load=v.fetch
        for key,path in (
            ('report-musique-s1.json',('seed',)),
            ('report-musique-s1.json',('script',)),
            ('report-musique-s1.json',('timing',)),
            ('availability-musique-s1.json',('dataset',)),
            ('timing-musique-s1.json',('availability',)),
            ('paired-musique-s1.json',('same_sampled_calls_and_final_boards',)),
            ('mask-musique-s1.json',('runs','S','groups','no_alias','nonzero_readers')),
            ('mask-musique-s1.json',('runs','S','groups','alias_present','correct')),
            ('mask-musique-s1.json',('runs','RD','receipt')),
            ('effective-musique-s1.json',('matched_batches',)),
            ('effective-musique-s1.json',('runs','F-CS','counts','active_reader')),
            ('effective-musique-s1.json',('runs','S','counts','zero_steps')),
            ('overlap-musique-4-s1.json',('questions','interaction','0000')),
            ('surface-musique-s1-direct.json',('verifier',)),
            ('cost-musique-2-s1.json',('runs','RD-s1','first_union')),
            ('effective-musique-s1.json',('pairs','F-CS__S','boards_equal')),
            ('effective-musique-s1.json',('matched_batches',0,'by_arm','S','empty_steps')),
            ('paired-musique-s1.json',('rollouts',)),
            ('paired-musique-s1.json',('backend',)),
            ('timing-musique-s1.json',('heads',)),
        ):
            def changed(name):
                t=load(name)
                if str(name).endswith('/'+key):
                    z=t
                    for k in path[:-1]:z=z[k]
                    old=z[path[-1]]
                    if path[-1]=='boards_equal':
                        z[path[-1]]=513
                        return t
                    z[path[-1]]=[] if isinstance(old,list) else False if old is True else old+1 if type(old)is int else 'changed'
                return t
            with self.subTest(key=key,path=path),patch.object(v,'fetch',changed):
                with self.assertRaises(AssertionError):v.attest(1)

if __name__=='__main__':unittest.main()
