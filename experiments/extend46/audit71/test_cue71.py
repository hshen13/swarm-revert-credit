"""No models, no splits, no private content."""
from dataclasses import replace
from itertools import product
import unittest
import cue71 as c


class TestCue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs=c.example('exclusive',1,2,True)
        cls.results=c.exercise()['conditions']

    def test_balanced_controls(self):
        for result in self.results.values():
            for cell in result.values():
                for name,counts in cell.items():
                    self.assertEqual((counts['diagonal'],counts['conflicts']),(54,108))
                    self.assertEqual(counts['aligned_correct'],18 if name=='table_first' else 54)
                    self.assertEqual(counts['board_contrast'],'1' if name=='board_lookup' else '0')
                    self.assertEqual(counts['cue_contrast'],'1' if name=='cue_lookup' else '0')

    def test_receiver_and_seed(self):
        for grid,_ in self.inputs.values():
            for x,y in product(range(3),repeat=2):
                a,b=grid[x,x],grid[y,y]
                req=grid[x,y]
                self.assertEqual(req.text.split(c.MARK)[0],a.text.split(c.MARK)[0])
                self.assertEqual(req.text.split(c.MARK)[1],b.text.split(c.MARK)[1])
                self.assertEqual(replace(req,text=a.text),a)
                self.assertEqual(replace(req,text=b.text),b)

    def test_all_ignoring_rules(self):
        grid,targets=self.inputs['terminal']
        # Any deterministic rule of the cue alone has zero board contrast,
        # including refusals. The symmetric assertion holds for board alone.
        for outputs in product(['NONE']+['VALUE: '+t for t in targets],repeat=3):
            for axis,other in [(0,'cue'),(1,'board')]:
                observed=c.score({k:outputs[k[axis]] for k in grid},targets)
                self.assertEqual(observed[other+'_twice_sum'],0)

    def test_incomplete_or_misaligned(self):
        grid,targets=self.inputs['mediator']
        diag=[grid[i,i] for i in range(3)]
        for bad in (replace(diag[0],seed=0),replace(diag[0],text='extra'+diag[0].text),
                    replace(diag[0],input_ids=(1,)),diag[1]):
            with self.assertRaises(ValueError):c.cross([bad,*diag[1:]])
        out=c.response_grid(c.CueOnly(),grid)
        with self.assertRaises(ValueError):c.score(out,[targets[1],*targets[1:]])
        del out[2,1]
        with self.assertRaises(ValueError):c.score(out,targets)

    def test_all_none_in_denominator(self):
        grid,targets=self.inputs['mediator']
        s=c.finish(c.score({k:'NONE' for k in grid},targets))
        self.assertEqual((s['cells'],s['no_target'],s['aligned_correct'],s['neither']),(9,9,0,6))
        self.assertEqual((s['board_contrast'],s['cue_contrast']),('0','0'))


if __name__=='__main__':unittest.main()
