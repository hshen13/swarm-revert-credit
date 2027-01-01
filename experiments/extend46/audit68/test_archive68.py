"""Temporary scripted pairs only. No server or live model."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest, sys
import archive68 as a
import capacity68 as c
from test_export67 import _example,_pins
import export67 as x


class TestArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u,cls.review,cls.packet=_example()
        cls.seals=cls.u['seals']
        cls.data=cls.u['data']

    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()

    def put(self,i):
        return a.save(self.root,i,self.seals[i]['key'],*self.data[i],simulation=True)

    def load(self,i,ticket):
        return a.read(self.root,i,self.seals[i],ticket_pin=a.digest(ticket),simulation=True)

    def test_replay(self):
        tickets=[self.put(i) for i in range(len(self.data))]
        self.assertEqual(self.seals,[t['receipt'] for t in tickets])
        restored=[self.load(i,t) for i,t in enumerate(tickets)]
        self.assertEqual(restored,self.data)
        out=x.scripted(dict(self.u,data=restored),**_pins(self.u,self.review))
        self.assertEqual(a.digest(out),a.digest(self.packet))
        metrics=c.measure()
        lengths=[sum(t['files'][name]['size'] for t in tickets) for name in ('outer','supplement')]
        self.assertEqual(sum(lengths),metrics['totals']['archives']['gzip_bytes'])

    def test_once_and_order(self):
        t=self.put(0)
        with self.assertRaises(FileExistsError):self.put(0)
        with self.assertRaises(ValueError):self.load(0,self.put(1))
        for simulation,ref in [(False,self.seals[0]),(True,self.seals[1])]:
            with self.assertRaises(ValueError):
                a.read(self.root,0,ref,ticket_pin=a.digest(t),simulation=simulation)
        with self.assertRaises(ValueError):
            a.save(self.root,2,self.seals[0]['key'],*self.data[0],simulation=False)
        with self.assertRaises(ValueError):
            a.save(self.root,2,self.seals[0]['key'],self.data[0][0],self.data[1][1],simulation=True)
        self.assertEqual(self.load(0,t),self.data[0])

    def test_interrupted(self):
        original=a._put
        def stop(p,data):
            if p.name=='commit.json':raise OSError('simulated interruption')
            original(p,data)
        with patch.object(a,'_put',side_effect=stop):
            with self.assertRaises(OSError):self.put(0)
        self.assertEqual(len(list(a._path(self.root,0).iterdir())),2)
        with self.assertRaises(FileExistsError):self.put(0)
        with self.assertRaises(FileNotFoundError):self.load(0,{})

    def test_corruption(self):
        for i,name in enumerate(('outer.json.gz','supplement.json.gz','commit.json','unknown')):
            t=self.put(i)
            p=a._path(self.root,i)/name
            if name=='unknown':p.write_bytes(b'sidecar')
            else:
                data=p.read_bytes()
                p.write_bytes(bytes([data[0]^1])+data[1:])
            with self.assertRaises(ValueError):self.load(i,t)

if __name__=='__main__':unittest.main()
