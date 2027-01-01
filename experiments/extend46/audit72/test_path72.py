"""Independent reachability oracle and adversarial graph checks. CPU only."""
from itertools import product
import unittest
from path72 import solve,graph


def visit(children,starts,blocked):
    seen=set()
    queue=list(starts)
    while queue:
        u=queue.pop()
        if u in seen or u in blocked:continue
        seen.add(u)
        queue.extend(children[u])
    return seen


def brute(parents):
    children=[[] for _ in parents]
    for j,ps in enumerate(parents):
        for p in ps:children[p].append(j)
    sources=[i for i,ps in enumerate(parents) if not ps]
    alive=visit(children,sources,set())
    assert len(alive)==len(parents)
    for i in range(len(parents)):
        kept=visit(children,sources,{i})
        lost=alive-kept
        edge={j for j in kept if set(parents[j]) & lost}
        yield visit(children,[i],set())-{i},lost-{i},edge


class Paths(unittest.TestCase):
    def test_every_ordered_dag_through_five(self):
        examples=0
        for n in range(6):
            for masks in product(*(range(1<<i) for i in range(n))):
                parents=[[j for j in range(i) if k&(1<<j)] for i,k in enumerate(masks)]
                self.assertEqual(solve(parents),list(brute(parents)))
                examples+=1
        self.assertEqual(examples,1100)

    def test_split_and_rejoin(self):
        # Two parents do not guarantee survival. They may both need the same root.
        trie=solve([[],[0],[0],[1,2],[3]])
        self.assertEqual(trie[0],({1,2,3,4},{1,2,3,4},set()))
        self.assertEqual(trie[1],({3,4},set(),{3}))

    def test_live_alternative(self):
        self.assertEqual(solve([[],[],[0,1],[2],[0]])[0],({2,3,4},{4},{2}))

    def test_edges(self):
        b=[dict(wave=1,reader=i,value=v) for i,v in enumerate(('A','B','B'))]
        b.extend([dict(wave=2,reader=1,value='C'),dict(wave=3,reader=3,value='D')])
        tr={(1,i):[] for i in range(3)}
        tr.update({(2,1):['B','A'],(3,3):['B','C']})
        self.assertEqual(graph(b,tr),[[],[],[],[0,2],[3]])
        tr[3,3]=['B']
        with self.assertRaises(ValueError):graph(b,tr)

    def test_bad_parent_lists(self):
        for x in ([[0]],[[1],[]],[[],[0,0]],[[],[False]],[[],[-1]]):
            with self.assertRaises(ValueError):solve(x)


if __name__=='__main__':unittest.main()
