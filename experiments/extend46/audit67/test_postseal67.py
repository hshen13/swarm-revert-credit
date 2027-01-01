"""Synthetic packets only. No generation or real labels."""
from collections import defaultdict
from statistics import fmean
import sys, json, unittest, subprocess
import postseal67 as ps
from postseal67 import digest
from test_export67 import fixture


def demonstration():
    plan,seals,review,plans,packet=fixture()
    q=plans['natural'][0]['question']
    # Fake positive alias from the script, and one alias absent everywhere.
    alias=next(y for b in packet['blocks'] for r in b['rows']
               for y in r['answers'].values() if y and ps.qa._norm(y))
    clusters=[[q,5]]
    labels=[[q,['THE '+alias.upper()+'.','opaque synthetic alias']]]
    pins=dict(plans=digest(plans),plan=digest(plan),manifest=digest(seals),
              review=digest(review),packet=digest(packet),export_source=packet['source'],
              scoring_source=ps.source(),clusters=digest(clusters),labels=digest(labels))
    data=dict(plans=plans,plan=plan,seals=seals,review=review,packet=packet,
              arms=list(dict.fromkeys(x['arm'] for x in plan['policies'])),pins=pins)
    return data,clusters,labels


def result():
    data,c,y=demonstration()
    report=ps._compute(**data,load_clusters=lambda:c,load_labels=lambda:y,simulation=True)
    counts={}
    for arm,groups in report['results'].items():
        counts[arm]={g:v['all']['statuses'] for g,v in groups.items()}
    return dict(schema=report['schema'],commitment=report['commitment'],
                snapshot=digest(report),counts=counts,scope='Scripted CPU only. Counts overlap across views.')


class Scoring(unittest.TestCase):
    def setUp(self):
        self.data,self.c,self.y=demonstration()
        self.calls=[]

    def get(self,k,table):
        self.calls.append(k)
        return table

    def run_packet(self,real=False,clusters=None,labels=None):
        f=ps.score if real else lambda **kw:ps._compute(**kw,simulation=True)
        return f(**self.data,load_clusters=clusters or (lambda:self.get('clusters',self.c)),
                 load_labels=labels or (lambda:self.get('labels',self.y)))

    def test_process_import(self):
        code="""import sys,postseal67 as p
bad={'inventory66','one_wave','test_export67','swarm','torch','bound','export67','transformers','vllm','replay_edges'}
if bad.intersection(sys.modules) or len(p.source())!=64: raise RuntimeError('impure scorer')
print(p.source())"""
        got=subprocess.check_output([sys.executable,'-B','-c',code],cwd=ps.D).decode().strip()
        self.assertEqual(got,ps.source())

    def test_scope(self):
        with self.assertRaisesRegex(ValueError,'simulation'):
            self.run_packet(True)
        self.assertFalse(self.calls)
        x=self.run_packet()
        self.assertEqual(self.calls,['clusters','labels'])
        self.assertEqual(x['schema'],'simulation67')
        self.assertNotIn('opaque synthetic alias',json.dumps(x,allow_nan=False))
        for arm,report in x['results'].items():
            self.assertEqual(set(report),{'natural_all','natural_common','natural_wave4','fixed_common'})
            for tag,total in [('natural_all',64),('natural_common',48),('natural_wave4',16),('fixed_common',48)]:
                a=report[tag]
                n=a['all']['statuses']
                self.assertEqual(sum(n.values()),total)
                self.assertEqual(set(a['by_seed']),{'1','2'})
                self.assertEqual(n['posted'],0 if tag=='natural_wave4' else 2)
                self.assertEqual(n['posted']==0,a['all']['posted_only'] is None)
                self.assertEqual(set(a['readouts']),set(ps.metrics.BRANCHES))
                for k,v in a['readouts'].items():
                    self.assertEqual(v['assigned'],total if k in ps.metrics.INTACT else n['posted'])
                    self.assertEqual(v['parsed']+v['unparsed'],v['assigned'])
                if n['posted']:
                    vals=a['all']['posted_only']['draw_zero']
                    for ref in ('factual','sham'):
                        for left,right in ps.metrics.DEPTH:
                            prefix=ref+'_minus_actual.'
                            self.assertAlmostEqual(vals[prefix+left+'_minus_'+right+'.mae'],
                                                   vals[prefix+left+'.mae']-vals[prefix+right+'.mae'])

    def test_repeated_rollouts_and_cluster(self):
        import test_inventory66 as prior
        import export67 as ex
        u=prior.build(width=16,n=3,arms=('RD',),seeds=(1,2),ordinals=(0,1))
        plan,seals,review,plans=u['plan'],u['seals'],prior.check(u),u['args'][0]['plans']
        packet=ex.scripted(u,plan_pin=digest(plan),seals_pin=digest(seals),review_pin=digest(review))
        clusters=[[0,4],[1,4],[2,7]]
        labels=[]
        for q in range(3):
            alias=next(y for b in packet['blocks'] for r in b['rows'] if r['question']==q
                       for y in r['answers'].values() if y and ps.qa._norm(y))
            labels.append([q,[alias]])
        pins=dict(plans=digest(plans),plan=digest(plan),manifest=digest(seals),review=digest(review),
                  packet=digest(packet),export_source=ex.source(),scoring_source=ps.source(),
                  clusters=digest(clusters),labels=digest(labels))
        test=ps._compute(plans,plan,seals,review,packet,arms=['RD'],pins=pins,simulation=True,
                         load_clusters=lambda:clusters,load_labels=lambda:labels)['results']['RD']
        for proto,tag in [('natural','natural_all'),('fixed','fixed_common')]:
            stats=test[tag]['all']
            self.assertEqual(stats['assigned']['support_clusters'],2)
            self.assertEqual(stats['assigned']['rollouts'],12)
            for anchor in ('factual','sham'):
                for full,short in (('EWR','H1'),('RD','R1')):
                    group=defaultdict(list)
                    for b in packet['blocks']:
                        if b['key']['protocol']!=proto:continue
                        for row,one in zip(b['rows'],b['one'],strict=True):
                            if row['status']!='posted':continue
                            q=row['question']
                            ans={**row['answers'],**one}
                            def em(k):
                                return int(ans[k] is not None and
                                           ps.qa._norm(ans[k])==ps.qa._norm(labels[q][1][0]))
                            def err(k):return abs((em('factual')-em(k))-(em(anchor)-em('actual')))
                            group[q,row['seed'],row['rollout']].append(err(full)-err(short))
                    n=sum(map(len,group.values()))
                    self.assertEqual(n,stats['applicable']['assigned_sources'])
                    for _ in range(2):
                        outer=defaultdict(list)
                        for key,v in group.items():outer[key[:-1]].append(fmean(v))
                        group=outer
                    expected=fmean(fmean(v) for v in group.values())
                    col=anchor+'_minus_actual.'+full+'_minus_'+short+'.mae'
                    self.assertAlmostEqual(stats['posted_only']['draw_zero'][col],expected,places=12)
                    sums=stats['support_sums']
                    j=sums['columns'].index(col)
                    pooled=sum(z['sums'][j] for z in sums['rows'])/len(group)
                    self.assertAlmostEqual(pooled,expected,places=12)

    def test_matches_score56(self):
        x=self.run_packet()['results']
        for spec in self.data['plan']['policies']:
            for p in ps.SCHEDULES:
                rows=next(b['rows'] for b in self.data['packet']['blocks']
                          if b['key']['policy']==spec['policy'] and b['key']['protocol']==p)
                pos=[a for a in self.data['plans'][p] if a['seed']==spec['seed']]
                prior=ps.qa.score(pos,rows,dict(self.y),plan_sha256=digest(pos),records_sha256=digest(rows),
                                  protocol=p,binary_policy=False)['all']
                now=x[spec['arm']]['fixed_common' if p=='fixed' else 'natural_all']['by_seed'][str(spec['seed'])]
                self.assertEqual(prior['statuses'],now['statuses'])
                old=prior['posted_only']['draw_zero']
                new=now['posted_only']['draw_zero']
                self.assertGreater(len(old.keys() & new.keys()),80)
                for k in old.keys() & new.keys():
                    self.assertAlmostEqual(old[k],new[k],places=12)

    def test_external(self):
        for k in self.data['pins']:
            if k in ('labels','clusters'):continue
            with self.subTest(field=k):
                before=self.data['pins'][k]
                self.data['pins'][k]='0'*64
                with self.assertRaises(ValueError):self.run_packet()
                self.data['pins'][k]=before
        self.data['arms'].reverse()
        with self.assertRaises(ValueError):self.run_packet()
        self.assertFalse(self.calls)

    def test_rehashed_packet(self):
        for bad in ('drop','swap','seal','key','missing','orphan','clone','malformed','rows','base','script'):
            with self.subTest(case=bad):
                self.data,self.c,self.y=demonstration()
                packet=self.data['packet']
                blocks=packet['blocks']
                b=blocks[-1]
                j=next(i for i,r in enumerate(b['rows']) if r['status']=='posted')
                k=next(i for i,r in enumerate(b['rows']) if r['status']!='posted')
                if bad=='drop': blocks.pop()
                if bad=='swap': blocks.reverse()
                if bad=='seal': b['seal']='0'*64
                if bad=='key': b['key']['index']+=1
                if bad=='missing': b['one'][j].pop('R1')
                if bad=='orphan': b['one'][k]={'H1':None,'R1':None}
                if bad=='clone':
                    block=blocks[0]
                    i=next(i for i,r in enumerate(block['rows']) if r['status']=='posted' and r['wave']==3)
                    block['one'][i]['H1']='inconsistent duplicate'
                if bad=='malformed': b['one'][j]['R1']='two\nlines'
                if bad=='rows': b['rows'].reverse()
                if bad=='base':
                    for row in b['rows']:row['answers']['repeat']='substituted replay'
                if bad=='script':packet['schema']='replay67'
                self.data['pins']['packet']=digest(packet)
                with self.assertRaises(ValueError):self.run_packet()
        self.assertFalse(self.calls)

    def test_review(self):
        for bad in ('ledger','base','waves','total','calls','negative','float'):
            with self.subTest(case=bad):
                self.data,self.c,self.y=demonstration()
                r=self.data['review']
                if bad=='ledger':r['ledger']=''
                if bad=='base':r['policies'][-1]['base']='0'*64
                if bad=='waves':r['waves']['natural']['4']['assigned']-=1
                if bad=='total':r['totals']['cut']+=2
                if bad=='calls':r['protocols']['fixed']['reused']+=2
                if bad=='negative':r['protocols']['natural']['new']=-1
                if bad=='float':r['protocols']['fixed']['cut']=0.
                self.data['pins']['review']=self.data['packet']['review']=digest(r)
                self.data['pins']['packet']=digest(self.data['packet'])
                with self.assertRaises(ValueError):self.run_packet()
        self.assertFalse(self.calls)

    def test_snapshots(self):
        baseline=self.run_packet()
        def mutate():
            for key in ('plans','plan','packet','pins','review','seals','arms'):
                self.data[key].clear()
            return self.c
        after=self.run_packet(clusters=mutate)
        self.assertEqual(baseline,after)

    def test_held_out_loaders(self):
        with self.assertRaises(ValueError):self.run_packet(clusters=lambda:[])
        self.assertFalse(self.calls)
        with self.assertRaises(ValueError):self.run_packet(labels=lambda:[])
        self.assertEqual(self.calls,['clusters'])
        self.data['pins']['clusters']=digest([[self.c[0][0],True]])
        with self.assertRaises(ValueError):self.run_packet(clusters=lambda:[[self.c[0][0],True]])
        self.assertEqual(self.calls,['clusters'])
        self.data['pins']['clusters']=digest(self.c)
        self.data['pins']['labels']=digest([[self.y[0][0],[]]])
        with self.assertRaises(ValueError):self.run_packet(labels=lambda:[[self.y[0][0],[]]])
        def fail():raise RuntimeError('secret')
        with self.assertRaisesRegex(ValueError,'^isolated table loader failed$'):self.run_packet(labels=fail)


if __name__=='__main__':
    if sys.argv[1:]==['--counts']:print(json.dumps(result(),sort_keys=True))
    else:unittest.main()
