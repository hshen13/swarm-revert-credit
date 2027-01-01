"""Synthetic integration and negative tests; never use this joint import in a real run."""
import unittest
from copy import deepcopy
import test_bound
from test_live import Live,Tokenizer,Scripted
from bound import _block,digest
import postseal

class TestRelease(unittest.TestCase):
    def test_pair(self):
        fixture=test_bound.Bound()
        fixture.setUp()
        fixture.build(3)
        plans,rows,receipt={},{},{}
        calls=[]
        def labels():
            calls.append(1)
            return {q:['EXAMPLE'] for q in fixture.views}
        for arm in ('left','right'):
            plans[arm]={}
            rows[arm]={}
            receipt[arm]={}
            for p,blocks in fixture.plans.items():
                plans[arm][p]=sum(blocks,[])
                arr=[]
                for i,plan in enumerate(blocks):
                    args=(fixture.api,Tokenizer(),fixture.sheet,fixture.pin,fixture.profile,
                          fixture.views[plan[0]['question']],plan,p,i)
                    data,_,_=_block(*args,engine=Live('reader',predict=Scripted().predict))
                    arr.extend(data)
                rows[arm][p]=arr
                receipt[arm][p]=dict(records=digest(arr),replay=digest(['fixture',arm]))
        clusters=[[0,0],[1,1],[2,0]]
        kw=dict(plan_pin=digest(plans),release_pin=digest(receipt),cluster_pin=digest(clusters),
                clusters=clusters,load_labels=labels,binary_policy=False)
        bad=deepcopy(rows)
        bad['right']['fixed'].pop()
        with self.assertRaises(ValueError):postseal.paired(plans,bad,receipt,**kw)
        with self.assertRaises(ValueError):postseal.paired(plans,rows,receipt,**dict(kw,clusters=clusters[:-1]))
        with self.assertRaises(ValueError):postseal.paired(plans,rows,receipt,**dict(kw,release_pin='0'*64))
        self.assertEqual(calls,[])
        out=postseal.paired(plans,rows,receipt,**kw)
        self.assertEqual(calls,[1])
        for result in out['results'].values():
            self.assertEqual({k:v['em_bridge']['source_rows'] for k,v in result.items()},
                           dict(natural_all=36,natural_common=27,natural_wave4=9,fixed_common=27))
if __name__=='__main__':unittest.main()
