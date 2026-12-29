import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from division import a,repeats,run,row
import task, core, test_analysis

class FieldTests(unittest.TestCase):
    def test_overlap(self):
        masks,clean=repeats(task,task.generate("test"))
        self.assertEqual({k:int(v.sum()) for k,v in masks.items()},dict(A=4,B=5,C=1,D=6,solo=0))
        self.assertEqual(clean.sum(),50)

    def test_accuracy_without_new_division(self):
        xs=task.generate('train')
        base=core.decisions(test_analysis.mock_policy(''),xs)
        current=core.decisions(test_analysis.mock_policy('BC'),xs)
        # The full test profile inventory here comes only from synthetic train mocks.
        with TemporaryDirectory() as d,patch.object(task,"generate",side_effect=lambda split:xs),\
             patch("division.repeats",return_value=({},a.np.ones(64,dtype=bool))):
            root=Path(d)
            test_analysis.make_seal(root,base,current)
            results=run(root)
            self.assertTrue(results["original_rule"]["learned_coordination_supported"])
            self.assertTrue(results["original_tests"]["interaction"]["estimate"]>0)
            for k in ("fields_gain","fields_interaction","gain_corrected_bits_base_receiver","fields_vs_card"):
                self.assertEqual(results["tests"][k]["estimate"],0)
                self.assertEqual(results["tests"][k]["p_holm"],1)

    def test_genuine_choice(self):
        x=next(x for x in task.generate('train') if len(x['fields_B'])==len(x['fields_C'])==2)
        q=str(task.route(x))
        base=core.decisions(test_analysis.mock_policy("BC"),[x])[0]["out"]
        both_left=dict(base)
        both_left["C"+q]=both_left["B"+q]
        d=row(task,x,both_left,base)
        self.assertEqual(d['fields']-d['fields_00'],1)
        self.assertEqual(d['interaction'],0)
        self.assertEqual(d['north_true']+d['south_true'],2)

    def test_barrier(self):
        with TemporaryDirectory() as d,patch.object(task,'generate',side_effect=AssertionError('early')):
            with self.assertRaises(FileNotFoundError): run(Path(d))

if __name__=='__main__': unittest.main()
