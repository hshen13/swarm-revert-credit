"""CPU analysis of stored MuSiQue training assignments only. No model queries."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
from math import exp,fsum,isfinite,isclose
import importlib.util,json,os,sys
J=Path('/workspace/arr_swarm/rounds/extend46')
GPIN='c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa'
PLAN='82b481f1c7a10b097fd632a202a40083f8108d4f075fa40e7c9a0803c6e7b1b9'

def ring(ep,seeds):
    keys=[sha256(json.dumps(['shuffle46',ep,seed,i],ensure_ascii=False,separators=(',',':')).encode()).digest()
          for i,seed in enumerate(seeds)]
    n=len(keys)
    assert len(set(keys))==n
    order=sorted(range(n),key=keys.__getitem__)
    result=[0]*n
    for i,src in enumerate(order):result[order[i-1]]=src
    assert sorted(result)==list(range(n)) and (n<=1 or all(i!=j for i,j in enumerate(result)))
    return result

def close(x,y):
    assert isclose(x,y,rel_tol=1e-11,abs_tol=1e-11),(x,y)

def combine(seq):
    seq=list(seq)
    nums={}
    for key in set().union(*(r.keys() for r in seq)):
        a=[r.get(key,0) for r in seq]
        nums[key]=sum(a) if all(type(v) is int for v in a) else fsum(a)
    return nums

def tally(cards,src):
    n=len(cards)
    assert sorted(src)==list(range(n))
    c=Counter(posts=n,episodes=1,empty=int(n==0),singleton=int(n==1))
    for i,j in enumerate(src):
        direct,s,wave,reader,np,nc,hit=cards[i]
        d2,s2,w2,r2,_,_,h2=cards[j]
        assert all(isfinite(t) for t in (direct,s,d2,s2))
        x,x2=s-direct,s2-d2
        z,d,y=s2-s,d2-direct,x2-x
        close(z,d+y)
        c['moved']+=i!=j
        c['nonzero']+=s!=0
        c['nonzero_perm']+=s2!=0
        c['nonzero_direct']+=direct!=0
        c['nonzero_difference']+=x!=0
        c['flips_direct_to_s']+=s*direct<0
        c['flips_both_large_direct_to_s']+=s*direct<0 and min(abs(s),abs(direct))>.001
        c['direct_vs_s_support']+=bool(s)!=bool(direct)
        c['alias']+=hit
        c['active_alias']+=hit and s!=0
        c['alias_positive']+=hit and s>0
        c['alias_positive_perm']+=hit and s2>0
        c['alias_negative']+=hit and s<0
        c['alias_negative_perm']+=hit and s2<0
        c['nonalias_flips']+=not hit and s*s2<0
        c['support_change']+=bool(s)!=bool(s2)
        c['prompt']+=np*bool(s)
        c['prompt_perm']+=np*bool(s2)
        c['completion']+=nc*bool(s)
        c['completion_perm']+=nc*bool(s2)
        for suffix,value in [('',z),('_direct',d),('_delta',y)]:
            c['net'+suffix]+=value
            c['square'+suffix]+=value*value
            c['l1'+suffix]+=abs(value)
        c['cross']+=2*d*y
        c['shift_direct']+=d!=0
        c['shift_delta']+=y!=0
        c['delta_only']+=d==0 and y!=0
        c['cancellation']+=z==0 and d!=0
        c['shifted']+=z!=0
        if z!=0:
            kind='two_zero' if x==x2==0 else 'equal_nonzero' if x==x2 else 'unequal'
            c[kind]+=1
            c['l1_'+kind]+=abs(z)
            c['same_reader']+=reader==r2
            c['same_wave']+=wave==w2
            c['same_hit_status']+=hit==h2
            c['assigned_hit_to_other']+=h2 and not hit
            c['assigned_other_to_hit']+=hit and not h2
            c['shift_large']+=abs(z)>.001
            c['flips']+=s*s2<0
            c['flips_both_large']+=s*s2<0 and min(abs(s),abs(s2))>.001
            c['pos_neg']+=s>0 and s2<0
            c['neg_pos']+=s<0 and s2>0
            c[kind+'_flips']+=s*s2<0
    assert c['nonzero']==c['nonzero_perm']
    for label,key in [('shift','shifted'),('delta','nonzero_difference'),('support_change','support_change'),
                      ('flip','flips'),('active','nonzero')]:
        c['any_'+label]=int(bool(c[key]))
    for k in ['net','net_direct','net_delta']:close(c.pop(k,0),0)
    close(c['square'],c['square_direct']+c['square_delta']+c['cross'])
    for k in ['shifted','shift_delta','nonzero_difference','two_zero','flips','support_change','l1','l1_direct','l1_delta',
              'square','square_direct','square_delta','cross']:
        c[k+'_per_board']=c[k]/max(1,n)
    return dict(c)

def run(arm,seed,g,v,tasks,prompts,shared):
    receipt,pin,updates=g.prove(arm,seed)
    home=g.W/'results/clean_train'/receipt['run']
    steps=[]
    for u,entry in enumerate(updates,1):
        def read(name):
            path=home/f'update_{u}'/(name+'.json')
            return g.read(path,receipt['files'][path.relative_to(g.W).as_posix()])
        assert entry['step']==u and entry['summary_sha256']==g.sha(home/f'update_{u}/summary.json')
        rows=read('rollout')['rows']
        outputs=read('advantages')['outputs']
        scores=read('scores')
        calls,observed=g.index_actions(rows,outputs,seed,u,list(tasks)[(u-1)*16:u*16])
        t,raw=g.check_credits(arm,rows,tasks,scores,observed)
        table=scores['scoring']['union_calls']
        idx=scores['scoring']['union_index']
        pos=0
        parts=[]
        for j,r in enumerate(rows):
            ep=r['episode']
            _,gold=tasks[r['problem']]
            aliases=set(map(g.norm,gold))
            groups=[set(map(v.norm,group)) for group in prompts.aliases(gold)]
            assert set().union(*groups)==aliases
            def score(board,ks):
                values=set(v.norm(c['value']) for c in board)
                return sum(exp(fsum(table[k]['tokens'])) for group,k in zip(groups,ks,strict=True) if values&group)
            board=r['waves'][-1]['board']
            links={(w['wave'],a['reader']):a['triggers'] for w in r['waves'] for a in w['readers']}
            base=score(board,idx['G'][j])
            assert base==scores['factual'][ep][1] and idx['D'][pos]==idx['H'][pos]==idx['G'][j]
            pos+=1
            actions=[(w['wave'],a['reader'],a['call']) for w in r['waves'] for a in w['readers'] if a['posted']]
            seeds=[a['seed'] for _,_,a in actions]
            src=ring(ep,seeds)
            assert src==g.permute(ep,seeds,list(range(len(board))))
            cards=[]
            for i,(c,(wave,reader,call)) in enumerate(zip(board,actions,strict=True)):
                assert c['wave']==wave and c['reader']==reader
                direct=board[:i]+board[i+1:]
                hard=v.edit(board,links,i,True)[0]
                d=base-score(direct,idx['D'][pos])
                s=base-score(hard,idx['H'][pos])
                assert raw[ep,call['action']]==s and (direct!=hard or d==s)
                hit=g.norm(c['value']) in aliases
                cards.append((d,s,wave,reader,call['prompt_tokens'],call['completion_tokens'],hit))
                pos+=1
            for i,(_,_,call) in enumerate(actions):
                expect={'MATCH':float(cards[i][-1]),'S':cards[i][1],'SHUFFLE':cards[src[i]][1]}[arm]
                assert observed[ep,call['action']]==expect
            parts.append(tally(cards,src))
        assert len(parts)==64 and pos==len(idx['D'])==len(idx['H'])
        a=combine(parts)
        assert t['posts']==a['posts'] and t['empty']==a['empty']
        if arm=='SHUFFLE':assert a['shifted']==t['changed_assignments'] and a['any_shift']==t['changed_rollouts']
        if u==1:
            assert shared.setdefault(seed,(receipt['union_sha256'],parts))==(receipt['union_sha256'],parts)
        steps.append(dict(summary=entry['summary_sha256'],counts=a))
    assert len(steps)==8 and g.sha(J/f"fit50/verified/musique/{receipt['run']}.json")==pin
    return dict(receipt=pin,union=receipt['union_sha256'],steps=steps,counts=combine(s['counts'] for s in steps))

def main(k):
    assert __debug__ and 1<=k<=5 and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    f=J/'audit61/groups8.py'
    assert f.resolve()==f and sha256(f.read_bytes()).hexdigest()==GPIN
    spec=importlib.util.spec_from_file_location('groups8',f)
    g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    assert Path.cwd()==g.W
    v,tasks,_=g.validate_runtime()
    from swarm.runtime import snapshot
    from transformers import AutoTokenizer
    prompts=v.PromptCheck(AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True))
    shared={};runs={}
    for arm in ('S','MATCH','SHUFFLE'):
        for s in range(1,6 if arm=='S' else k+1):
            assert not (J/'STOP').exists()
            runs[f'{arm}-s{s}']=run(arm,s,g,v,tasks,prompts,shared)
    assert not (J/'STOP').exists()
    return dict(script=g.sha(Path(__file__)),protocol=PLAN,training_only=True,k=k,groups=GPIN,
        runtime=g.RUNTIME,runs=runs,note='Reordered S in stored training actions. Only SHUFFLE applied this rule in training. No model runs.')
if __name__=='__main__':print(json.dumps(main(int(sys.argv[1])),sort_keys=True,allow_nan=False))
