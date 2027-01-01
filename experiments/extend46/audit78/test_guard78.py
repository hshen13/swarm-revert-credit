"""Synthetic handoff and negative cases. No real loader, model, or labels."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest,json,sys
import guard78 as g
from guard78 import digest
sys.path.insert(0,str(g.J/'audit75'))
g.pin(g.J/'audit75/dryrun75.py','dd2442aa85b4b41a0102f0bbcd1bd00cc7cd4edf629dd36b70127136d4f0abfb')
import dryrun75 as d
import test_export67 as f

SRC='7eaba2ae950abd50e11cb947896d4d2d4ee8adecacb00b3500f8875dab0df777'
PINS=dict(plan_pin=d.PLAN,seals_pin=d.MANIFEST,review_pin=d.REVIEW,source_pin=SRC)
LEDGER='6696aa9bb0ee95b42337b7a806be4a84880711adc408528e0b9dcdefb9da8a61'

def ensure(ok):
    if not ok:raise ValueError('fixture regression')

def exercise():
    """Two independent reviews of one simulated tape. End before scoring."""
    ensure(g.source()==SRC and g.e is d.exporter)
    with TemporaryDirectory(prefix='guard78-') as tmp:
        folder=Path(tmp).resolve()/'case'
        u=d._capture(folder)
        def read():
            return d.packet.c.reader(folder/'raw',u['plan'],u['seals'],u['tickets'],
                 plan_pin=d.PLAN,manifest_pin=d.MANIFEST,tickets_pin=u['tickets_pin'],simulation=True)
        tape=read()
        proof=g.scripted(dict(u,data=tape),**PINS)
        ensure(proof['effective_ledger']==LEDGER and proof['canonical']['packet']==d.PACKET)
        ensure(proof['simulation'] and tape.verify_all()==8)
        out=folder/'stage'
        out.mkdir(mode=0o700)
        opts={k:v for k,v in PINS.items() if k!='source_pin'}
        writer=d.packet.Writer(out,u['plan'],u['seals'],**opts,simulation=True)
        tape=read()
        checked=g.scripted(dict(u,data=tape),**PINS,expected=digest(proof),emit=writer.emit)
        ensure(tape.verify_all()==8 and checked==proof)
        commit=writer.finish(checked['canonical'])
        b,views,r=u['args']
        review=g.e.m._review(u['plan'],u['work'],views,u['seals'],plan_pin=d.PLAN,seals_pin=d.MANIFEST,
                load=read(),context=lambda p:(d.fixture.Tokenizer(),d.fixture.frozen(d.fixture.ROOT)),simulation=True)
        ensure(digest(review)==d.REVIEW)
        for name,count in proof['counts'].items():
            if name in review['totals']:ensure(count==review['totals'][name])
        ensure(proof['counts']['supplement_calls']==review['totals']['new'])
        plans=b['plans']
        pins=dict(plans=digest(plans),plan=d.PLAN,manifest=d.MANIFEST,review=d.REVIEW,
                  packet=d.PACKET,stream_source=d.STREAM,commit=commit)
        checked_projection=d._project(dict(plans=plans,plan=u['plan'],seals=u['seals'],review=review,
                              root=out,arms=u['kwargs']['arms'],pins=pins))
        ensure(checked_projection==json.loads((g.J/'audit75/dryrun.json').read_bytes()))
        return dict(proof=proof,projection=checked_projection,pin=digest(proof),synthetic_only=True,model_calls=0)

class TestGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u,cls.review,cls.old=f._example()

    def test_unapproved(self):
        out=[]
        with self.assertRaisesRegex(ValueError,'unapproved'):
            g.scripted(self.u,**PINS,expected='0'*64,emit=lambda *p:out.append(p))
        self.assertFalse(out)

    def test_no_callback_without_pin(self):
        with self.assertRaises(ValueError):
            g.scripted(self.u,**PINS,emit=lambda *_:None)
        with self.assertRaises(ValueError):
            g.scripted(self.u,**PINS,expected='0'*64)

    def test_missing_or_substituted(self):
        bad=dict(self.u,data=self.u['data'][:-1])
        with self.assertRaises(ValueError):g.scripted(bad,**PINS)
        swapped=list(self.u['data'])
        swapped[0],swapped[1]=swapped[1],swapped[0]
        with self.assertRaises(ValueError):g.scripted(dict(self.u,data=swapped),**PINS)

    def test_unpinned_source(self):
        with self.assertRaises(ValueError):
            g.scripted(self.u,**dict(PINS,source_pin='1'*64))

    def test_sim_not_live(self):
        with self.assertRaises((ValueError,AssertionError)):
            g.live(*self.u['args'],self.u['seals'],**self.u['kwargs'],**PINS,
                load=lambda n:self.fail('simulation must be rejected first'),
                context=lambda p:self.fail('no credentials'))

    def setup_monitor(self):
        _,work=g.e.m.compile_plan(*self.u['args'],**self.u['kwargs'],simulation=True)
        return g.Monitor(work,self.u['seals'],self.u['data'].__getitem__,None)

    def test_double_pass_required(self):
        m=self.setup_monitor()
        m[0]
        with self.assertRaises(ValueError):m.accept(0,self.old['blocks'][0])
        with self.assertRaises(ValueError):m[0]
        with self.assertRaises(ValueError):m.finish({'header':{}},PINS,True,SRC)

    def test_late_block_replacement(self):
        m=self.setup_monitor()
        for i in range(len(m)):m[i]
        m[0]
        bad=deepcopy(self.old['blocks'][0])
        bad['rows'][0]['answers']['factual']='unrelated'
        with self.assertRaises(ValueError):m.accept(0,bad)
        with self.assertRaises(ValueError):m[1]

if __name__=='__main__':
    if sys.argv[1:]==['--demo']:print(json.dumps(exercise(),sort_keys=True,allow_nan=False))
    else:unittest.main()
