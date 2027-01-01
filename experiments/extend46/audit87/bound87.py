"""Capacity planning only. MuSiQue training board prefixes, no answers or held questions."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json,sys,subprocess,os
J=Path('/workspace/arr_swarm/rounds/extend46')
R=Path('/dev/shm/arr_swarm_extend46')
W=R/'fit50/musique'
SCAN='52072b9753e7f0ebbc3efbccad5f3157c5d2a034d459585d6c496a94a2f39d5d'
RT='8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9'
INPUT='f534206d811b7e783aac29f430d583c686f978194019197cf5aeb8c022e192e6'
REV='c202236235762e1c871ad0ccb60c8ee5ba337b9a'
TOK='5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'
ARMS=('F-CS','S','R0','RD')
def checked(p,pin):
    b=p.read_bytes()
    assert sha256(b).hexdigest()==pin
    return b

def main():
    assert __debug__ and Path.cwd()==W and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    checked(W/'runtime.sha256',RT)
    subprocess.run(['sha256sum','--quiet','-c','runtime.sha256'],check=True)
    scan=json.loads(checked(R/'storage87.ozRGzg/files87.json',SCAN))['runs']
    import swarm.ours_a13_relay as a
    from swarm.tasks import TaskInput
    from swarm import runtime
    from swarm.ours_a13 import QWEN
    from transformers import AutoTokenizer
    root=Path(runtime.snapshot(QWEN))
    assert root.name==REV
    checked(root/'tokenizer.json',TOK)
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    items=list(map(json.loads,checked(W/'plan/clean/train.inputs.jsonl',INPUT).splitlines()))
    assert all(set(i)=={'id','question','evidence'} for i in items)
    tasks={i['id']:TaskInput(i['id'],'T1',i['question'],tuple(i['evidence']),()) for i in items}
    assert len(items)==len(tasks)==128
    out=dict(source=sha256(Path(__file__).read_bytes()).hexdigest(),scan=SCAN,inputs=INPUT,runtime=RT,
             tok=TOK,rev=REV,arms=ARMS,seeds={},training_only=True,model_calls=0,
             scope='First k cards of completed training boards. No search cap, answers, accuracy or held data.')
    for seed in range(1,6):
        refs={}
        for arm in ARMS:
            head=f'{arm}-s{seed}'
            receipt=scan['musique/'+head]['receipt']
            ref=json.loads(checked(J/f'fit50/verified/musique/{head}.json',receipt))
            assert ref['run']==head and ref['runtime']==RT and ref['dataset']=='musique' and ref['caps']==[64,32]
            refs[head]=ref['files']
        batches=[]
        seen=set()
        for step in range(1,9):
            assert not (J/'STOP').exists()
            panels=[]
            for head,files in refs.items():
                key=f'results/clean_train/{head}/update_{step}/rollout.json'
                rows=json.loads(checked(W/key,files[key]))['rows']
                data={(r['episode'],r['problem']):r['waves'][-1]['board'][:4] for r in rows}
                assert len(rows)==len(data)==64 and (not panels or data.keys()==panels[0].keys())
                assert step>1 or not panels or data==panels[0]
                panels.append(data)
            assert seen.isdisjoint(panels[0])
            seen.update(panels[0])
            cache={}
            def render(cards,ep,p):
                q=a.answer_request(tasks[p],ep,5,cards,True,a.VALUE_PROMPTS,prime=True)
                assert q.cap==32 and not q.adapter
                key=(q.system,q.text)
                if key not in cache:
                    ids=tok.apply_chat_template([{'role':'system','content':q.system},{'role':'user','content':q.text}],
                            tokenize=True,add_generation_prompt=True,return_dict=False,enable_thinking=False)
                    cache[key]=tuple(ids)
                return cache[key]
            def size(cards,ep,p):return len(render(cards,ep,p))
            counts={k:Counter() for k in (1,2,4)}
            for ep,p in sorted(panels[0]):
                prev=False
                for k,t in counts.items():
                    boards=[panel[ep,p][:k] for panel in panels]
                    m=min(map(len,boards))
                    n=max(map(len,boards))
                    prefix=[size(b[:m],ep,p) for b in boards]
                    common=set.intersection(*({(size(list(x),ep,p),i) for i in range(1,m+1) for x in combinations(b,i)} for b in boards))
                    assert not prev or common
                    prev=bool(common)
                    length,num=max(common,default=(size([],ep,p),0))
                    # Independently enumerate using the exact tie rule, compare actual token sequences.
                    menus=[];options=[]
                    for b in boards:
                        menu={};pool={}
                        for nsel in range(len(b)+1):
                            for idx in combinations(range(len(b)),nsel):
                                ids=render([b[j] for j in idx],ep,p)
                                menu.setdefault((len(ids),nsel),ids)
                                pool.setdefault((len(ids),nsel),set()).add(ids)
                        menus.append(menu)
                        options.append(pool)
                    joint=set.intersection(*(set(menu) for menu in menus))
                    assert joint-{(size([],ep,p),0)}==common
                    exact=[menu[length,num] for menu in menus]
                    original=[render(b[:m],ep,p) for b in boards]
                    assert all(len(ids)==length for ids in exact)
                    for label,docs in (('equal_cards',original),('exact',exact)):
                        t[label+'_changed']+=int(len(set(docs))>1)
                        t[label+'_all_different']+=int(len(set(docs))==4)
                        for j,l in combinations(range(len(ARMS)),2):
                            t[label+'_'+ARMS[j]+'_'+ARMS[l]]+=int(docs[j]!=docs[l])
                    # Identifiability ceiling only. Do not use token inequality as a selection rule.
                    def potential(j,l,keys):
                        return any(len(options[j][key] | options[l][key])>1 for key in keys)
                    upper=False
                    for j,l in combinations(range(len(ARMS)),2):
                        pair=ARMS[j]+'_'+ARMS[l]
                        keys=menus[j].keys() & menus[l].keys()
                        target=max((z for z in keys if z[1]),default=(size([],ep,p),0))
                        pair_any=potential(j,l,keys)
                        all_any=potential(j,l,joint)
                        slots=menus[j][target]!=menus[l][target]
                        assert (not slots or pair_any) and (not all_any or pair_any)
                        assert exact[j]==exact[l] or all_any
                        upper=upper or all_any
                        t['possible_'+pair]+=int(all_any)
                        t['pair_possible_'+pair]+=int(pair_any)
                        t['pair_exact_'+pair]+=int(slots)
                        t['pair_nonempty_'+pair]+=int(target[1]>0)
                    t['possible_changed']+=int(upper)
                    t['lost_variation']+=int(len(set(original))>1 and len(set(exact))==1)
                    t['new_variation']+=int(len(set(original))==1 and len(set(exact))>1)
                    t['unchanged_selection']+=int(original==exact)
                    t.update(episodes=1,all_empty=int(n==0),any_empty=int(m==0),positive_no_match=int(m>0 and not common),
                             prefix_match=int(m>0 and len(set(prefix))==1),matched=int(bool(common)),selected=num,
                             retained_min=int(num==m>0),prefix_cards=m,prefix_gap=max(prefix)-min(prefix),tokens=length,
                             shared_identical=int(bool(m) and all(b[:m]==boards[0][:m] for b in boards)))
            batches.append(dict(counts=counts,rendered=len(cache)))
        assert len(seen)==512 and len(set(p for _,p in seen))==128
        out['seeds'][seed]=batches
    return out
if __name__=='__main__':print(json.dumps(main(),sort_keys=True))
