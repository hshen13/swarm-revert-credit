from unittest import TestCase
from whiteboard import run, run_assigned, validate, parsed
from credit import Card,cone

class BoardTest(TestCase):
    def test_example(self):
        def generate(wave,system,requests):
            if wave==1:
                self.assertEqual([r[0] for r in requests],[0,1,2])
                return ["VALUE: Mira Chen","VALUE: 1998","NONE"]
            if wave==2:
                self.assertEqual([r[0] for r in requests],[2])
                self.assertIn("board value(s): Mira Chen.",requests[0][1])
                return ["VALUE: Kyoto"]
            self.assertEqual(requests[0][0],"answerer")
            return ["ANSWER: Kyoto"]
        trace=run_assigned("Where was Luma's founder born?",
               (("Origins\nMira Chen founded Luma.",),("Dates\nLuma opened in 1998.",),
                ("Mira Chen\nMira Chen was born in Kyoto.",)),generate)
        self.assertEqual(trace.answer,"Kyoto")
        self.assertEqual(cone(trace.board,0)[0],{0,2})
        self.assertEqual(trace.posts,(0,1,None,2))

    def test_invalid(self):
        evidence=["Example\nThe person was born in Kyoto and founded Example."]
        for text in ["NONE","VALUE: invisible","VALUE: Example","VALUE: Kyoto\njunk"]:
            self.assertIsNone(validate(text,1,0,evidence,(),(),()))
        self.assertIsNone(validate("VALUE: Kyoto",2,0,evidence,(),(Card(1,2,"Kyoto"),),()))
        self.assertIsNone(parsed("MORE"))
        self.assertIsNone(parsed("An answer: red"))

    def test_empty(self):
        def generate(wave,system,requests):
            self.assertNotIn("gold-secret",str(requests))
            return ["NONE" if isinstance(i,int) else "ANSWER: blue" for i,_,_ in requests]
        trace=run("toy","Which color?",[],generate)
        self.assertEqual(trace.stop_wave,2)
        self.assertEqual(trace.answer,"blue")
        self.assertEqual(trace.board,())
