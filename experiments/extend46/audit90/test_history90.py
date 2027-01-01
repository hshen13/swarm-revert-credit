"""Offline fixtures and cross-checks. No data files beyond the pinned aggregate records."""
from pathlib import Path
from hashlib import sha256
import json,sys,random,unittest
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import span90 as a
s,m=a.s,a.m
E=D.parent/'evidence'/'audit90'
def check(path,pin):
    b=path.read_bytes()
    assert sha256(b).hexdigest()==pin
    return json.loads(b) if path.suffix=='.json' else b

class History(unittest.TestCase):
    def test_pins(self):
        check(D/'HISTORY_PLAN_zh.md','08ecc0a82a318c1aff48a94cc3fc53dcea2505ed426399100c1a5da97f0e6cb4')
        check(D/'SPAN_PLAN_zh.md','ec1eed2ff8b470b1c18b0dc2b4764168fc3d909615c3f7a67af072d949d1b115')
        self.assertEqual(m.h(D/'span90.py'),'1642a0c7fa745e6e81b89d0251043d8cc173ea0a76d21b31ec7c29ed299e3460')
    def test_preflight(self):
        x=check(E/'history.json','fd6cd98439972f580069ecba9fabc784e0c7d0e7c38c8ae1df34a7041063ddb9')
        self.assertEqual(x['source'],m.h(D/'history90.py'))
        self.assertEqual(x['pinned'],m.HASH)
        self.assertEqual(set(x['profiles']),set(m.HASH))
        self.assertEqual(len(x['pairs']),72)
        self.assertEqual(sum(r['n'] for r in x['profiles'].values()),1434)
        for i,r in x['profiles'].items():
            self.assertEqual(r['lexical_empty'],0)
            self.assertEqual(r['unique_queries'],r['n'])
            self.assertEqual(r['n'],m.N[i.split('/')[1]])
            for j in m.HASH:
                if i==j:continue
                row=x['pairs'][i+'>'+j]
                self.assertEqual(row['n'],x['profiles'][j]['n'])
                for k in ('id','q','q_old','body','body_old','body_component','hops','question_near','passage_near'):
                    self.assertEqual(row[k],0)
                self.assertEqual(row['component'],row['indirect']+row['title'])
        self.assertEqual(x['pairs']['musique/train>musique/held']['component'],289)
    def test_linkage(self):
        self.assertEqual(m.groups([dict(t={1},b={2}),dict(t={3},b={4}),dict(t={1},b={4}),dict(t={2},b={1})],['t','b']),[0,0,0,3])
        self.assertIn('cafe',m.forms('ＣaＦÉ')[0])
    def test_jaccard(self):
        rng=random.Random(4790)
        for cut in (17,18):
            for i in range(12):
                docs=[set(rng.sample(range(42),rng.randrange(1,39))) for j in range(41)]
                show=lambda u:' '.join(map(str,u))
                idx=m.Near(map(show,docs),cut)
                for d in docs:
                    for f in [d,d^set(rng.sample(range(42),rng.randrange(1,12)))]:
                        self.assertEqual(idx.hit(show(f)),any(20*len(f&t)>=cut*len(f|t) for t in docs))
            xs=list(map(str,range(20)))
            idx=m.Near([' '.join(xs)],cut)
            self.assertTrue(idx.hit(' '.join(xs[:cut])))
            self.assertFalse(idx.hit(' '.join(xs[:cut-1])))
    def test_reader(self):
        d={'title':'] "["','paragraph_text':'end]word\\n[' ,'is_supporting':True}
        f=dict(d,title='other',is_supporting=False)
        data=json.dumps(dict(id='2hop__2_3',paragraphs=[d,f])).encode()[:-1]+b',"answer":<unparseable>'
        val=[x['title']+'\n'+x['paragraph_text'] for x in [d,f]]
        key='musique:2hop__2_3'
        self.assertIsNone(s.parse_allowed(data[:24],{}))
        self.assertEqual(s.parse_allowed(data,{key:val}),(key,val[:1]))
        with self.assertRaises(AssertionError):s.parse_allowed(data,{key:val[::-1]})
        for k in ['answers','is_supporting','outcome']:
            with self.assertRaises(AssertionError):
                m.row(dict(id='2hop__2_3',question='q',evidence=val,**{k:False}),'musique')
    def test_ngrams(self):
        w=' '.join(map(str,range(20)))
        u=a.index(['cat\n'+w,'dog\n'+w])
        self.assertTrue(a.search(u,['cat\n'+w])['same20'])
        self.assertTrue(a.search(u,['cat\n'+w])['different20'])
        self.assertFalse(a.search(u,['cat\n0 1 2 3','dog\n4 5 6 7'])['8'])
        self.assertFalse(s.partial(['c\n0 1 2 3','t\n4 5 6 7'],s.norm)[1])
        self.assertFalse(a.search(u,['cat\n0 1 2 3 4 5 6'])['8'])
        self.assertTrue(a.search(u,['cat\n0 1 2 3 4 5 6 7'])['8'])
        self.assertFalse(a.search(u,['cat\n0 1 2 3 4 5 6 7'])['20'])
    def test_concordance(self):
        h=check(E/'history.json','fd6cd98439972f580069ecba9fabc784e0c7d0e7c38c8ae1df34a7041063ddb9')
        x=check(E/'support.json','d7bccc60cb29cebfe7ac2f21d41ea62f805109f8991f8cb55158c7fc315df688')
        y=check(E/'span.json','5af926d11ee28fd5a5f24f40d43f3c3f69aee160dd6f0ed764b7fd9e4d262add')
        self.assertEqual(x['helper'],h['source'])
        self.assertEqual(x['script'],m.h(D/'support90.py'))
        self.assertEqual(y['script'],m.h(D/'span90.py'))
        self.assertEqual(y['helper'],x['script'])
        self.assertEqual(y['source_split'],x['source_split'])
        self.assertEqual(x['raw'],s.RAW)
        self.assertEqual(x['pinned'],h['pinned'])
        self.assertEqual(x['old_support_clusters'],dict(components=164,largest=14,singletons=121))
        self.assertEqual(x['spans'],x['transfer_rule'])
        self.assertEqual(len(x['spans']),18)
        for k,t in x['spans'].items():
            self.assertEqual(t['title'],h['pairs'][k]['title_old'])
            self.assertEqual(t['span20']<=t['span8']<=t['union']<=t['n'],True)
            self.assertEqual(t['neither']+t['union'],t['n'])
        for d,clean in [('hotpot',272),('wiki',287)]:
            idx=json.loads((D.parent.parent/'qa'/(d+'-index.json')).read_bytes())
            t=x['transfer_rule']['musique/train>'+d+'/held']
            self.assertEqual(t['neither'],clean)
            for a1,b1 in [('span20','20'),('span8','8'),('title','titles')]:
                self.assertEqual(t[a1],idx['shared_with_train'][b1])
        for q in x['musique_to_old'].values():
            self.assertEqual(q['raw'],q['normalized'])
            self.assertFalse(any(q['body'].values()))
        for k,t in y['counts'].items():
            self.assertEqual(t['title'],x['musique_to_old']['train']['normalized'][k])
            for n in ['8','20']:
                self.assertEqual(t['either'+n],t['title']+t[n]-t['both'+n])
                self.assertLessEqual(t['same'+n],t['both'+n])
            self.assertEqual(t['20'],10 if k=='any>any' else 0)
        t=y['counts']['any>any']
        r=x['spans']['musique/train>musique/held']
        self.assertEqual([t[k] for k in ('8','20','either8')],[r[k] for k in ('span8','span20','union')])
        self.assertEqual([y['counts']['support>support'][k] for k in ('title','8','20','different8')],[26,2,0,2])
if __name__=='__main__':unittest.main()
