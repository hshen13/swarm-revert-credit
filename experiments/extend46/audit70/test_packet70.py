"""CPU-only disk tests with the existing eight scripted blocks. No model or labels."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import gzip,json,sys,unittest

import packet70 as p
from packet70 import c,a,wire,digest
import export70 as x
import test_export67 as f


def params(u,review):
    return dict(simulation=True,**f._pins(u,review))


def exercise():
    u,review,packet=f._example()
    with TemporaryDirectory() as d:
        root=Path(d).resolve()
        raw,out=root/'raw',root/'out'
        for folder in (raw,out):folder.mkdir(mode=0o700)
        pins=[digest(a.save(raw,i,ref['key'],*pair,simulation=True))
              for i,(ref,pair) in enumerate(zip(u['seals'],u['data'],strict=True))]
        read=c.reader(raw,u['plan'],u['seals'],pins,plan_pin=digest(u['plan']),
                      manifest_pin=digest(u['seals']),tickets_pin=digest(pins),simulation=True)
        args=(out,u['plan'],u['seals'])
        kwargs=params(u,review)
        w=p.Writer(*args,**kwargs)
        receipt=x.scripted(dict(u,data=read),**f._pins(u,review),emit=w.emit)
        assert read.verify_all()==len(pins)
        commit=w.finish(receipt)
        assert digest(packet)==receipt['packet']=='36047025d3b7190e870ede4f53bca0b604555727b3d414141bcf2b0c7a1e2e5b'
        load=p.Reader(*args,**kwargs,commit_pin=commit,packet_pin=digest(packet))
        assert all(wire(load(i))==wire(b) for i,b in enumerate(packet['blocks']))
        assert load.verify_all()==len(pins)
        return dict(simulation=True,blocks=len(load),packet=digest(packet),
                    raw_members=sum(t['raw'] for t in w.tickets),
                    compressed_members=sum(t['size'] for t in w.tickets),
                    commit_bytes=(out/p.COMMIT).stat().st_size,packet_bytes=len(wire(packet)),
                    total_written=sum(z.stat().st_size for z in out.iterdir()),
                    largest_member=max(t['raw'] for t in w.tickets),source=receipt['source'])


class Packets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u,cls.review,cls.packet=f._example()
        cls.kw=params(cls.u,cls.review)
        cls.blocks=cls.packet['blocks']
        cls.receipt=dict(header={k:v for k,v in cls.packet.items() if k!='blocks'},
                         source=x.source(),packet=digest(cls.packet),count=len(cls.blocks))

    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name).resolve()
        self.args=(self.root,self.u['plan'],self.u['seals'])
        self.w=p.Writer(*self.args,**self.kw)

    def write(self):
        for i,b in enumerate(self.blocks):self.w.emit(i,b)

    def read(self,commit,**kw):
        opts=dict(self.kw,commit_pin=commit,packet_pin=digest(self.packet))
        return p.Reader(*self.args,**dict(opts,**kw))

    def test_entire_pipeline(self):
        result=exercise()
        self.assertEqual(result['blocks'],8)
        self.assertEqual(result['total_written'],result['compressed_members']+result['commit_bytes'])
        self.assertEqual(result['packet_bytes'],253702)

    def test_pins_and_no_overwrite(self):
        self.write()
        commit=self.w.finish(self.receipt)
        self.assertEqual(self.read(commit)(4),self.blocks[4])
        for k in ('plan_pin','review_pin','seals_pin','commit_pin','packet_pin','simulation'):
            with self.subTest(k=k),self.assertRaises(ValueError):
                self.read(commit,**{k:False if k=='simulation' else '0'*64})
        with self.assertRaises(ValueError):p.Writer(*self.args,**self.kw)
        with self.assertRaises(ValueError):self.w.finish(self.receipt)
        (self.root/p.COMMIT).write_bytes(b'{}')
        with self.assertRaises(ValueError):self.read(commit)

    def test_partial(self):
        self.w.emit(0,self.blocks[0])
        with self.assertRaises(ValueError):self.w.emit(0,self.blocks[0])
        with self.assertRaises(ValueError):self.w.emit(1,self.blocks[1])
        with self.assertRaises(ValueError):self.w.finish(self.receipt)
        self.assertFalse((self.root/p.COMMIT).exists())

    def test_missing_and_wrong_order(self):
        with self.assertRaises(ValueError):self.w.emit(0,self.blocks[1])
        with self.assertRaises(ValueError):p.Writer(*self.args,**self.kw).finish(self.receipt)
        self.assertFalse((self.root/p.COMMIT).exists())

    def test_export_failure(self):
        self.w.emit(0,self.blocks[0])
        with patch.object(a,'_put',side_effect=OSError('simulated disk failure')):
            with self.assertRaises(OSError):self.w.emit(1,self.blocks[1])
        self.assertEqual([f.name for f in self.root.iterdir()],[p.name(0)])
        with self.assertRaises(ValueError):self.w.finish(self.receipt)

    def test_modified_payload(self):
        blocks=json.loads(wire(self.blocks))
        blocks[0]['rows'][0]['boards']['factual'].clear()
        if blocks[0]==self.blocks[0]:blocks[0]['rows'][0]['boards']['factual'].append({})
        for i,b in enumerate(blocks):self.w.emit(i,b)
        with self.assertRaisesRegex(ValueError,'packet or directory'):self.w.finish(self.receipt)
        self.assertFalse((self.root/p.COMMIT).exists())

    def test_reread_and_poison(self):
        self.write()
        commit=self.w.finish(self.receipt)
        r=self.read(commit)
        (self.root/p.name(1)).write_bytes((self.root/p.name(3)).read_bytes())
        with self.assertRaises(ValueError):r(1)
        with self.assertRaises(ValueError):r(2)
        with self.assertRaises(ValueError):self.read(commit)

    def test_damaged_disk_before_commit(self):
        self.write()
        part=self.root/p.name(0)
        part.write_bytes(part.read_bytes()[:-1])
        with self.assertRaises(ValueError):self.w.finish(self.receipt)
        self.assertFalse((self.root/p.COMMIT).exists())

    def test_trailing_member(self):
        self.write()
        part=self.root/p.name(1)
        s=part.read_bytes()+gzip.compress(b'')
        part.write_bytes(s)
        self.w.tickets[1].update(sha256=a.sha(s),size=len(s))
        with self.assertRaisesRegex(ValueError,'concatenated'):self.w.finish(self.receipt)

    def test_substituted_header(self):
        self.write()
        header=dict(self.receipt['header'],schema='replay67')
        with self.assertRaises(ValueError):self.w.finish(dict(self.receipt,header=header))

    def test_sidecar(self):
        self.write()
        (self.root/'unexpected').write_bytes(b'')
        with self.assertRaises(ValueError):self.w.finish(self.receipt)


if __name__=='__main__':
    if sys.argv[1:]==['--counts']:print(json.dumps(exercise()))
    else:unittest.main()
