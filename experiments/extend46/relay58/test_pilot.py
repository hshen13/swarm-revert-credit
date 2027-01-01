"""End-to-end synthetic gates, preservation, sealed replay, and process sequencing."""
from pathlib import Path
import unittest,tempfile,os
from unittest.mock import patch
from copy import deepcopy
from contextlib import ExitStack
from test_verify import fixture
import pilot as p

def make(signal=.01):
    m,profile,d=fixture(signal)
    data={'hf':d['hf'],'hf_repeat':deepcopy(d['hf']),**{k:v for k,v in d.items() if k!='hf'}}
    return m,profile,data

class Tests(unittest.TestCase):
    def setUp(self):
        ctx=ExitStack()
        self.addCleanup(ctx.close)
        self.tmp=Path(ctx.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.out=self.tmp/'trial'
        self.ram=self.tmp/'log'
        self.out.mkdir()
        self.ram.mkdir()
        ctx.enter_context(patch.dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        ctx.enter_context(patch.multiple(p,OUT=self.out,RAM=self.ram,location=lambda:None,predecessor=lambda:None,
                                       anchor=lambda:dict(synthetic=True)))
        self.m,self.profile,self.data=make()
        ctx.enter_context(patch.object(p,'inputs',return_value=(self.m,self.profile)))
        ctx.enter_context(patch.object(p.verify,'MANIFEST',p.digest(self.m)))

    def inputs(self,duplicate=False):
        p.put(self.out/'start.json',p.anchor())
        for j,stage in enumerate(p.STAGES):
            pid=1 if duplicate else j+1
            p.put(self.out/f'{stage}.begin.json',dict(pid=pid,start_ns=10*j+1,stage=stage))
            p.put(self.out/f'{stage}.end.json',dict(pid=pid,end_ns=10*j+5,stage=stage))
            p.put(self.out/f'{stage}.exit.json',dict(status=0,stage=stage))
            (self.ram/f'{stage}.log').write_bytes(b'synthetic')
        for key,record in self.data.items():p.put(self.out/(key+'.json'),record)

    def test_valid(self):
        self.inputs()
        self.assertTrue(p.reconstruct()['passed'])
        self.assertEqual(p.finalize(0),'pass')
        self.assertEqual(p.review(),'pass')
        with self.assertRaises(ValueError):p.finalize(0)
        with self.assertRaises(FileExistsError):p.put(self.out/'hf.json',{})
        (self.out/'mix.json').write_bytes(b'{}')
        with self.assertRaises(ValueError):p.review()

    def test_wrong_process(self):
        self.inputs(duplicate=True)
        with self.assertRaises(ValueError):p.reconstruct()
        self.assertEqual(p.finalize(0),'execution_error')
        self.assertEqual(p.review(),'execution_error')

    def test_truncated(self):
        p.put(self.out/'start.json',p.anchor())
        (self.out/'hf.json').write_bytes(b'{broken')
        self.assertEqual(p.finalize(124),'execution_error')
        self.assertEqual(p.review(),'execution_error')
        self.assertEqual((self.out/'hf.json').read_bytes(),b'{broken')
        self.assertEqual(p.i.read(self.out/'seal.json')['exit'],124)

    def test_missed_activation(self):
        # Retain all tokens; mask an equal subset of each of the three role strata.
        groups={}
        for j,x in enumerate(self.m):groups.setdefault(x['role'],[]).append(j)
        silent=[i for indices in groups.values() for i in indices[::4]]
        for k in p.verify.SERVE:
            for idx in silent:
                r=self.data[k]['rows'][idx]
                r['logp']=[-1.]*len(r['logp'])
        self.inputs()
        report=p.reconstruct()
        self.assertTrue(report['reports']['hf']['passed'] and report['reports']['hf_repeat']['passed'])
        self.assertEqual(report['status'],'fail')
        self.assertEqual(report['reports']['supplement']['groups']['all']['failed_requests'],16)
        self.assertEqual(p.finalize(0),'fail')
        self.assertEqual(p.review(),'fail')

    def test_inconclusive(self):
        self.data=make(0)[2]
        self.inputs()
        self.assertEqual(p.finalize(0),'inconclusive')
        self.assertEqual(p.review(),'inconclusive')

    def test_malformed(self):
        del self.data['mix_repeat']
        with self.assertRaises(ValueError):p.validate(self.m,self.profile,self.data)

if __name__=='__main__':unittest.main()
