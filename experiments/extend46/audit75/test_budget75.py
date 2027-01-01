"""Negative controls on in-memory copies of archived headers only."""
from unittest import TestCase,main
from unittest.mock import patch
import budget75 as b

class TestBudget(TestCase):
    def reject(self,tail,alter):
        original=b.read
        seen=[]
        def changed(path):
            data,pin=original(path)
            if path.as_posix().endswith(tail):
                seen.append(tail)
                alter(data)
            return data,pin
        with patch.object(b,'read',changed):
            with self.assertRaises(AssertionError):b.account(4)
        self.assertTrue(seen)
    def test_caps(self):
        self.reject('/verified/musique/RD-s4.json',lambda x:x.update(caps=[32,16]))
    def test_seed(self):
        self.reject('paired-musique-s4.json',lambda x:x.update(seed_index=3))
    def test_union(self):
        self.reject('cost-musique-2-s1.json',lambda x:x['runs']['R0-s1'].update(first_union='0'*64))
    def test_missing_zero(self):
        self.reject('cost-musique-F-CS-s4.json',lambda x:x['runs']['F-CS-s4']['zero_steps'].pop())
    def test_unbalanced_calls(self):
        self.reject('cost-musique-S-s2.json',lambda x:x['runs']['S-s2']['totals'].update(policy_calls=100))
    def test_placeholder(self):
        for value in (0,6,True,'4'):
            with self.assertRaises(AssertionError):b.account(value)

if __name__=='__main__':main()
