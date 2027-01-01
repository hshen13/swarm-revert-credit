"""Negative controls use in-memory copies only. Never touch archived measurements."""
import unittest
from unittest.mock import patch
import verify65 as v

class Checks(unittest.TestCase):
    def test_baseline(self):
        self.assertEqual(v.attest()['totals']['rollouts'],2048)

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
        ):
            def changed(name):
                t=load(name)
                if str(name).endswith('/'+key):
                    z=t
                    for k in path[:-1]:z=z[k]
                    old=z[path[-1]]
                    z[path[-1]]=[] if isinstance(old,list) else False if old is True else old+1 if type(old)is int else 'changed'
                return t
            with self.subTest(key=key,path=path),patch.object(v,'fetch',changed):
                with self.assertRaises(AssertionError):v.attest()

if __name__=='__main__':unittest.main()
