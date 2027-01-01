"""Factual-only boundaries. Development fixtures, no private inputs or keys."""
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import dev_run as dev
from dev_run import p,x,pinned,Simulated
import predict59 as pred

class Projection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        args,_,items,pairs=dev.setup()
        cls.item=items[0]
        cls.pair=pairs[0]
        cls.ns,cls.v=pinned()
        cls.rows=x.cycle(args[0],items[:1],pairs[:1],'natural',*args[1:],
                        engine=Simulated(args[1],args[2],args[3]))[0]
        cls.r=p.factual(cls.rows['factual'][0],cls.pair)

    def predict(self,r):
        return pred.board_only(r,self.item,self.pair,self.ns,self.v)

    def test_no_downstream_data(self):
        r=self.rows['factual'][0]
        z=deepcopy(r)
        z['answer']='INJECTED_ANSWER'
        z['waves'][-1]['answerer']['text']='INJECTED_RESULT'
        z['audit52']['calls']=[]
        self.assertEqual(self.r,p.factual(z,self.pair))
        self.assertNotIn(b'INJECTED',p.raw(self.r))
        self.assertEqual(self.predict(self.r),self.predict(p.factual(z,self.pair)))
        for key in ('gold','answer','kind','supporting','intervention'):
            with self.assertRaises(ValueError):self.predict(dict(self.r,**{key:True}))

    def test_reject(self):
        for a in ('drop_primary','rerun','sham'):
            with self.assertRaises(ValueError):p.factual(self.rows[a][0],self.pair)
        with self.assertRaises(ValueError):self.predict(dict(self.r,pair=self.pair[::-1]))
        for scope in ('board','proposal','trigger','mask'):
            q=deepcopy(self.r)
            if scope=='board':q['waves'][0]['board'][0]['value']='MISMATCH'
            if scope=='proposal':q['waves'][0]['readers'][0]['call']['text']='VALUE: X'
            if scope=='trigger':q['waves'][1]['readers'][0]['triggers']=[]
            if scope=='mask':q['waves'][0]['readers'][0]['call']['mask']=True
            with self.assertRaises(ValueError):self.predict(q)

    def test_files(self):
        with TemporaryDirectory() as where:
            f=Path(where)/'facts'
            stream=[(0,proto,self.rows,None) for proto in p.SCHEDULES]
            def seal(folder,raw):
                return p.commit(folder,raw,[self.item],[self.pair],run_seal='test',view_pin='view',batch=1)
            with self.assertRaises(ValueError):seal(f.parent/'partial',stream[:1])
            with self.assertRaises(ValueError):seal(f.parent/'order',stream[::-1])
            pin=seal(f,stream)
            def process(folder):
                return pred.run(self.ns,self.v,[self.item],[self.pair],f,pin,'test','view',1,folder)
            self.assertEqual(process(f.parent/'a'),process(f.parent/'b'))
            with self.assertRaises(ValueError):process(f/'inside')
            with self.assertRaises(FileExistsError):process(f.parent/'a')
            end=f/('0000-'+p.SCHEDULES[-1]+'.json')
            end.write_bytes(end.read_bytes()+b' ')
            with self.assertRaises(ValueError):process(f.parent/'c')
            self.assertFalse((f.parent/'c').exists())

    def test_no_first_accepted(self):
        r=deepcopy(self.r)
        first=r['waves'][0]
        for x in first['readers']:
            x.update(check='none',posted=False,call=dict(text='NONE'))
        first['board']=[]
        r['waves']=[first,dict(wave=2,readers=[],board=[])]
        result=self.predict(r)['edits']
        self.assertEqual(result['drop_first_accepted']['mask'],[])
        self.assertTrue(all(not x['present'] and not any(x['predictions'].values()) for x in result.values()))

if __name__=='__main__':unittest.main()
