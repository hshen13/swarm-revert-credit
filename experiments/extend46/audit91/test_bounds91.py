from pathlib import Path
import json,unittest,sys
from itertools import product
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bounds91 as a
def partitions(s='0'):
    if len(s)==6:
        yield s
        return
    for i in range(2+max(map(int,s))):yield from partitions(s+str(i))
class TestBounds(unittest.TestCase):
    def test_all_partitions(self):
        seq=list(partitions())
        self.assertEqual(len(set(seq)),203)
        for s in seq:
            self.assertGreaterEqual(a.exhaustive(s),1)
    def test_equal_inputs_cancel(self):
        b=a.sizes('012012')
        self.assertEqual([b[k] for k in ('hard','rd','first_I','deep_I','full_I')],[1,1,0,0,0])
        self.assertEqual(a.sizes('012345')['deep_I'],2)
        self.assertEqual(a.sizes('012333')['deep_I'],1)
    def test_joint_loss(self):
        for l in product((0,1),repeat=6):
            d=a.direct(l)
            self.assertEqual(d['hard']+d['h1'],d['full0'])
            self.assertEqual(d['rd']+d['r1'],d['full1'])
            self.assertEqual(d['full1']-d['full0'],d['full_I'])
            self.assertEqual(d['deep_I']+d['first_I'],d['full_I'])
            self.assertEqual(d,{k:sum(x*y for x,y in zip(l,row)) for k,row in a.VECTORS.items()})
    def test_illegal_bins(self):
        x=[4,2,'012012',1]
        for bad in [[x,x],[[4,3,'012012',1]],[[4,4,'011011',1]],[[0,1,'000000',1]],
                    [[1,1,'012233',True]],[[1,1,'010003',1]],[[1,1,'123456',1]]]:
            with self.assertRaises(ValueError):a.bins(bad)
    def test_non_equal_weights(self):
        x=a.bins([[8,1,'012345',1],[8,2,'000000',7],[4,1,'012012',4]])
        s=a.summarize(x,3)
        self.assertEqual(s['deep_I']['board_mean_fraction'],'1/12')
        self.assertEqual(s['hard']['board_mean_fraction'],'3/8')
        self.assertEqual(s['hard']['slot_mean_limit'],5/192)
        self.assertEqual(s['hard']['root_mean_limit'],5/12)
    def test_projection(self):
        call=dict(text='unchanged',tokens=[2])
        obj=dict(answer='private',em=True,waves=[dict(wave=1,board=[],answerer_samples=[call],
              readers=[dict(reader=0,posted=False,triggers=[],check='none',call=call)])])
        clean=a.q.u.projected(obj)
        obj['em']=False;obj['answer']='new';call['tokens']=[]
        self.assertEqual(clean,a.q.u.projected(obj))
        self.assertNotIn('answer',json.dumps(clean))
    def test_frequencies(self):
        d=a.audit()
        self.assertEqual((d['empty'],d['exposures']),(32,105498))
        self.assertEqual(d['limits']['deep_I']['nonzero_possible'],9)
        self.assertEqual(d['counts']['all']['table']['deep_union']['roots'],71)
    def test_incomplete_histogram(self):
        y=a.read(a.E/'audit91/questions.json',a.QUEST)['counts']['all']
        y['table']['deep_I']['histogram'].pop()
        with self.assertRaises(ValueError):a.check_hist('all',y)
if __name__=='__main__':unittest.main()
