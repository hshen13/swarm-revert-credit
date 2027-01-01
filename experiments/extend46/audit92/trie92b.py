"""Isolated CPU validation. Never patch, import into, or modify the running trainer."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
import importlib.util,json,math,os
H='d91f1faa907265209b590e351febd5ec6ca9e6574340864a1bf2db496cbc58ba'
REFERENCE='62bcb8e89c76a0bbbd9d3406624b1afacebd05ac7da0a0412b8c64ef8a0129ba'
TRAIN='4fd8b85a3ea48625f225842be547f1615e70615aa4842affd17d1f2b172dfb90'
OLD='5875a96191303e49c796b0d01444a90ffda950295817162075153f941051be1c'

def disjoint(scores,selection,queries,*,diagnostics=None):
    """Candidate replacement for probabilities. Supply the same logical query list as scores."""
    index,gate=selection
    if type(index)!=int or index<0 or index>=len(scores) or len(queries)!=len(scores):
        raise ValueError('invalid logical index')
    probs=[]
    trie={}
    last=None
    flags=[]
    for i,(s,c,ok) in enumerate(zip(scores[index],queries[index],gate,strict=True)):
        if type(ok)!=bool or not math.isfinite(s) or s>0:raise ValueError('bad log score or gate')
        suffix=c['completion_ids']
        prompt=c['prompt_ids']
        if not prompt or not suffix or c.get('terminal_token_ids') or c['temperature']!=1:
            raise ValueError('unsupported event')
        if i and last!=prompt:raise ValueError('different conditioning')
        last=prompt
        node=trie
        for tok in suffix:
            if type(tok)!=int or tok<0:raise ValueError('not a token id')
            node=node.setdefault(tok,{})
        if None in node:raise ValueError('token-identical aliases must be grouped first')
        node[None]=i
        probs.append(math.exp(s));flags.append(ok)
    if not probs:raise ValueError('empty group')
    out=[]
    for allowed in [[True]*len(flags),flags]:
        stack=[trie]
        kept=set()
        while stack:
            node=stack.pop()
            k=node.get(None)
            if k is not None and allowed[k]:
                kept.add(k)
            else:
                stack.extend(x for t,x in node.items() if t is not None)
        value=sum(x for j,x in enumerate(probs) if j in kept)
        if not 0<=value<=1:
            if diagnostics is None:raise ValueError('inconsistent disjoint mass')
            if not math.isfinite(value) or value<0:raise ValueError('invalid disjoint mass')
            tag='all' if not out else 'gated'
            diagnostics[tag+'_over']+=1
            diagnostics[tag+'_peak']=max(diagnostics[tag+'_peak'],value)
            diagnostics[tag+'_excess_gt_1e_minus_6']+=int(value>1+1e-6)
            diagnostics[tag+'_active_mask']+=int(out!=[] or all(flags))
        out.append(value)
    return tuple(out)

def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    p=Path(__file__).resolve().with_name('prefix92.py')
    if not p.exists():p=Path('/dev/shm/arr_swarm_extend46/prefix92.vUK0uD/prefix92.py')
    assert p.resolve()==p and sha(p)==H
    spec=importlib.util.spec_from_file_location('pref',p)
    u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
    assert u.h(Path('runtime.sha256'))==u.PINS['musique']
    assert sha('code/swarm/learning46.py')==TRAIN and sha('code/swarm/ours_a21_response.py')==OLD
    from swarm import learning46 as train
    from swarm import ours_a21_response as response
    assert sha(train.__file__)==TRAIN and sha(response.__file__)==OLD
    process,filter_ref=u.process,u.filtered
    seen=Counter()
    def filter_check(seq,eligible,tokenlogs):
        orig,alt,info=filter_ref(seq,eligible,tokenlogs)
        scores=[[math.fsum(t) for t in tokenlogs]]
        # Suffixes are from the frozen tokenizer. No synthetic prompt is scored.
        q=[[dict(prompt_ids=[0],completion_ids=ids,temperature=1) for ids in seq]]
        selection=0,eligible
        assert list(train.probabilities(scores,selection))==orig
        new=disjoint(scores,selection,q,diagnostics=seen)
        assert list(new)==alt
        seen.update(groups=1,changed=int(orig!=alt),changed_gated=int(orig[1]!=alt[1]))
        return orig,list(new),info
    def wrapper(v,pc,tasks,arm,folder,ref):
        credit=v.credit46
        count=0
        def check(arm,rows,tasks,scores,prompts,probability):
            nonlocal count
            expected,detail=credit(arm,rows,tasks,scores,prompts,probability)
            items={p:SimpleNamespace(answers=gold) for p,(_,gold) in tasks.items()}
            assert train.BINARY==v.BINARY46
            w=train.advantages(arm,rows,items,scores)
            out,_=train.partition(rows,[entry for group in w.values() for entry in group])
            measured={(r['episode'],r['action']):r['advantage'] for r in out}
            assert measured==expected and len(measured)==len(out)
            tag='source' if count==0 else 'shadow'
            seen.update({tag+'_actions':len(out),tag+'_steps':1})
            count+=1
            return expected,detail
        v.credit46=check
        try:
            ret=process(v,pc,tasks,arm,folder,ref)
            assert count==2
            return ret
        finally:v.credit46=credit
    u.process,u.filtered=wrapper,filter_check
    summary=u.main('musique')
    body=(json.dumps(summary,sort_keys=True,allow_nan=False)+'\n').encode()
    assert sha256(body).hexdigest()==REFERENCE and seen['source_steps']==272
    assert seen['source_actions']==seen['shadow_actions']
    return dict(script=sha(__file__),scan=u.SCAN,original=OLD,training=TRAIN,reference=REFERENCE,
                checker=H,counts=seen,scope='Training records only. Offline, no new log scores, samples or updates.')
if __name__=='__main__':print(json.dumps(main(),sort_keys=True))
