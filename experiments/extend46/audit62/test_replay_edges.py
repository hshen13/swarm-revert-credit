"""Scripted CPU only. No trained checkpoint, private input or target answer."""
from collections import Counter
from copy import deepcopy
import json,sys,unittest
import replay_edges as x
import test_bound as fixture

def cases():
    f=fixture.Bound()
    f.setUp()
    for m in (2,16):
        f.build(m)
        for p,blocks in f.plans.items():
            for i,plan in enumerate(blocks):
                view=f.views[plan[0]['question']]
                args=(f.api,fixture.Tokenizer(),f.sheet,f.pin,f.profile,view,plan,p,i)
                engine=fixture.Live('reader',predict=fixture.Scripted().predict)
                rows,arc,bill=x.b._block(*args,engine=engine)
                sig=x.digest(arc)
                if x.b._block(*args,old=deepcopy(arc),seal=sig)!=(rows,arc,bill):
                    raise ValueError('base replay differs')
                yield m,(f.api,view,plan,p,rows,arc),sig

def exercise():
    totals={}
    for m,args,sig in cases():
        _,_,plan,p,rows,arc=args
        out=x._events(*args)
        if x.digest(arc)!=sig or len(out)!=len(plan):
            raise ValueError('unexpected mutation or denominator')
        z=totals.setdefault(f'{p}-{m}',Counter())
        z['blocks']+=1
        for i,(entry,row) in enumerate(zip(out,rows,strict=True)):
            status=row['status']
            if entry['index']!=i or entry['status']!=status:
                raise ValueError('incorrect slot')
            z['positions']+=1
            z[status]+=1
            c=entry['counts']
            if status!='posted':
                if c or status not in ('uncalled','unposted'):
                    raise ValueError('inactive branch scored')
                continue
            summary=c['summary']
            if summary['roots']!=1:
                raise ValueError('incorrect posted count')
            for k in ('children','edges'):
                if c[k].get('all',{}).get('n',0)!=summary[k]:
                    raise ValueError('inconsistent totals')
            for name,field in [('rd_saved','rd_saved'),('exclusive','hard_lost')]:
                if c['children'].get(name,{}).get('n',0)!=summary[field]:
                    raise ValueError('inconsistent strata')
            z.update(summary)
    return dict(scope='scripted CPU fixtures only',source=x.sources(),groups=totals)

class Bridge(unittest.TestCase):
    def test_full(self):
        groups=exercise()['groups']
        self.assertEqual(set(groups),{'natural-2','natural-16','fixed-2','fixed-16'})
        for k,v in groups.items():
            p,m=k.split('-')
            self.assertEqual(v['positions'],v['blocks']*int(m)*(x.b.paired.END[p]-1))
            self.assertEqual(v['positions'],sum(v[s] for s in ('posted','unposted','uncalled')))
            self.assertEqual(v['roots'],v['posted'])
        for name in ('posted','unposted','uncalled','children','edges'):
            self.assertGreater(sum(v[name] for v in groups.values()),0,name)

    def test_faults(self):
        _,args,seal=next(t for t in cases() if any(r['status']=='posted' for r in t[1][4]))
        api,view,plan,p,rows,arc=args
        j=next(i for i,r in enumerate(rows) if r['status']=='posted')
        fake='0'*64
        for fault in ('native','request','seed','offset','position','board','order','view','digest'):
            aa,bb,cc,dd,ee=deepcopy((view,plan,rows,arc,p))
            group=dd['calls']['groups']
            where=next(t for t in dd['proof']['offsets'] if t['branch'].endswith('/actual'))
            rec=group[where['start']][0]
            if fault=='native': dd['proof']['rows'][j]['native']['actual']['sha256']=fake
            if fault=='request': rec['request']=fake
            if fault=='seed': rec['seed']+=1
            if fault=='offset': where['calls']+=1
            if fault=='position': cc.pop()
            if fault=='board':
                cc[j]['boards']['RD']=[{'invalid':True}]
                dd['records_sha256']=x.digest(cc)
            if fault=='order': bb.reverse()
            if fault=='view': aa['question']='different input'
            if fault=='digest': dd['records_sha256']=fake
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                x._events(api,aa,bb,ee,cc,dd)
        self.assertEqual(x.digest(arc),seal)

    def test_pins(self):
        fake='0'*64
        for source,seal in [(fake,x.digest({})),(x.sources(),fake)]:
            with self.assertRaises(ValueError):
                x.replay(None,{},None,None,None,None,None,None,saved={},seal=seal,source_pin=source)

if __name__=='__main__':
    if sys.argv[1:]==['--counts']:
        print(json.dumps(exercise(),sort_keys=True,indent=2))
    else:
        unittest.main()
