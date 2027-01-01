"""Constructed tests for gates, edited score order, and literal alias controls."""
import itertools,unittest
import gate74 as g
import cues74 as c


class Diagnostics(unittest.TestCase):
    def test_all_pairs(self):
        cells=list(itertools.product(itertools.product((False,True),repeat=2),
                                     itertools.product((0,.125,.75),repeat=2)))
        def score(a,b):
            return sum(t*int(m) for m,t in zip(a[0],b[1]))
        for a,b in itertools.product(cells,repeat=2):
            gate,ctx,raw=g.component(a,b)
            aa,ab,ba,bb=score(a,a),score(a,b),score(b,a),score(b,b)
            self.assertEqual(gate,(aa-ba+ab-bb)*.5)
            self.assertEqual(ctx,(aa-ab+ba-bb)*.5)
            self.assertEqual(gate+ctx,aa-bb)
            self.assertEqual(raw,sum(a[1])-sum(b[1]))
            self.assertEqual(g.component(b,a),(-gate,-ctx,-raw))

    def test_interaction_sign_and_no_mask(self):
        views=[((m,),(x,)) for m,x in [(True,.25),(True,.125),(True,.25),(False,.5)]]
        _,(a,b,i)=g.evaluate(.25,views)
        self.assertEqual((a[0],b[0],i[0]),(.125,.25,.125))
        self.assertEqual(i[3],-.375)
        self.assertEqual(i[1]+i[2],i[0])
        self.assertTrue(i[-1])

    def test_closure(self):
        left=((False,),(1.,))
        right=((False,),(.25,))
        self.assertEqual(g.component(left,right),(0,0,.75))
        with self.assertRaises(ValueError):g.component(left,((True,False),(.25,)))
        data=[(0,False,True,False,False,1,g.evaluate(.5,[left,right,right,right])[1])]
        r=g.tally(data)
        self.assertEqual(r[g.NAMES[0]]['hidden_gt'],1)

    def test_lexical(self):
        def card(title,value='cue'):
            return dict(key=title,value=value,sentence='The other field')
        a,b,cue=card('Port West'),card('new'),card('Palm port westward')
        tag=lambda l,r:c.classify(l,r,{'port west'},str.casefold)
        self.assertEqual(tag([a,b],[a]),'fixed')
        self.assertEqual(tag([b,a],[a]),'moved')
        self.assertEqual(tag([cue],[b]),'absent')
        self.assertEqual(tag([a],[card('Port West','other')]),'changed')
        self.assertEqual(tag([a,a],[a]),'changed')
        self.assertEqual(c.classify([a],[a],{''},str.casefold),'unknown')


if __name__=='__main__':unittest.main()
