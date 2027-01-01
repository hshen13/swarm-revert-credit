"""Small DAGs and word boundaries. No access to questions."""
from pathlib import Path
from itertools import product
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paths92 as m

def brute(parents,root):
    live=set()
    for j,p in enumerate(parents):
        if j!=root and (not p or live.intersection(p)):live.add(j)
    def chains(k):
        if k==root:
            yield m.FULL
        else:
            for u,edge in parents[k].items():
                for chain in chains(u):yield edge & chain
    return {k:frozenset().union(*chains(k)) for k in range(len(parents)) if k not in live}

class Checks(unittest.TestCase):
    def test_word(self):
        self.assertFalse(m.match('art','cart'))
        self.assertFalse(m.match('',''))
        self.assertTrue(m.match('first part','the first part'))
        self.assertFalse(m.match('first par','the first part'))
        self.assertTrue(m.match('first part','first part'))

    def test_separate_doc(self):
        self.assertEqual(m.edge('art',['art','song'],'song','song'),{'route','hand'})
        self.assertEqual(m.edge('art',['cart','song'],'cart','cart'),{'route','paragraph_sub','sentence_sub'})
        self.assertEqual(m.edge('art',['art song'],'art song','song'),{'route','hand','paragraph','paragraph_sub'})
        self.assertEqual(m.edge('art',['art song'],'art song','art song'),m.FULL)
        with self.assertRaises(AssertionError):m.edge('art',['z'],'z','z')

    def test_intersection(self):
        a=frozenset(('route','hand'))
        b=frozenset(('route','sentence_sub'))
        graph=[{},{0:a},{0:b},{1:b,2:a}]
        self.assertEqual(m.paths(0,graph)[3],{'route'})
        graph[3][2]=b
        self.assertEqual(m.paths(0,graph)[3],b)
        self.assertNotIn(3,m.paths(1,graph))

    def test_all_small_dags(self):
        pairs=[(i,j) for src,dst in [([0],[1,2]),([1,2],[3,4]),([3,4],[5])] for i in src for j in dst]
        n=0
        for present in product([False,True],repeat=len(pairs)):
            for phase in range(4):
                graph=[{} for _ in range(6)]
                for k,((i,j),yes) in enumerate(zip(pairs,present,strict=True)):
                    if yes:graph[j][i]=frozenset(['route',m.NAMES[1+((3*k+phase)%5)]])
                for root in range(6):
                    self.assertEqual(m.paths(root,graph),brute(graph,root))
                    n+=1
        self.assertEqual(n,6144)

    def test_tallies(self):
        t=m.Tally()
        for q in ['a','a','b']:t.add(q,{'fixed_next':[{'route','hand'},{'route'}]})
        t.add('c',{})
        result=t.result()
        self.assertEqual(result['total']['roots'],4)
        row=result['groups']['fixed_next']
        self.assertEqual(row['route'],dict(pairs=6,roots=3,questions=2))
        self.assertEqual(row['hand'],dict(pairs=3,roots=3,questions=2))
        self.assertEqual(row['sentence'],dict(pairs=0,roots=0,questions=0))

if __name__=='__main__':unittest.main()
