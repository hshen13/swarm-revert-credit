"""Run from the experiment root. Recheck raw saved responses. No text is printed."""
from pathlib import Path
from itertools import chain
from collections import Counter
from hashlib import sha256
from json import loads, dumps
import sys,re,string
sys.path.insert(0,'eval')
from verify_runs import tokenizer_setup
tok,stops=tokenizer_setup()
def norm(t):
    flat=t.lower().translate(str.maketrans('','',string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',flat).split())
def em_f1(p,truths):
    if p is None: return 0,0.
    s=norm(p)
    if s in truths:return 1,1.
    special={'','yes','no','no answer'}
    if s in special:return 0,0.
    a=Counter(s.split())
    return 0,max([2*(a & Counter(g.split())).total()/(a.total()+len(g.split())) for g in truths-special] or [0.])
def extract(text,team,thinking):
    if team:
        text=text.strip()
        if not text.lower().startswith('answer:') or '\n' in text or '\r' in text: return None
    if (thinking and '</think>' not in text) or '<think>' in text.split('</think>')[-1]:return None
    text=re.sub(r'<\|channel>thought.*?<channel\|>','',text.split('</think>')[-1],flags=re.S)
    out=None
    for line in text.split('\n'):
        prefix,sep,tail=line.strip().partition(':')
        if sep and prefix.removeprefix('**').rstrip().lower() in ['answer','final answer'] and tail:
            out=tail.removeprefix('**').strip().strip('*').strip() or None
    return out
def matches(seq,m):
    return len(seq)==m['completion_tokens'] and sha256(dumps(seq,separators=(',',':')).encode()).hexdigest()==m['completion_sha256']
def roundtrip(c,m):
    text=c['text']; ids=tok.encode(text,add_special_tokens=False)
    def validates(s):
        return any(matches(s+e,m) for e in [[]]+[[eos] for eos in stops])
    if validates(ids): return 'canonical'
    tokens=tok.convert_ids_to_tokens(ids)
    vocab=roundtrip.vocab
    # Test alternate segmentation at an individual BPE boundary.
    for i in range(len(tokens)):
        for width in (1,2,3,4):
            if i+width>len(tokens):break
            word=''.join(tokens[i:i+width])
            for j in range(1,len(word)):
                left,right=word[:j],word[j:]
                if left in vocab and right in vocab:
                    alt=ids[:i]+[vocab[left],vocab[right]]+ids[i+width:]
                    if validates(alt) and tok.decode(alt,skip_special_tokens=False)==text:return 'alternate'
    return 'unresolved'
roundtrip.vocab=tok.get_vocab()
root=Path('results/eval')
labels=[loads(l) for l in Path('plan/clean/held.labels.jsonl').read_text().splitlines()]
assert len(labels)==len(set(r['id'] for r in labels))==300
n=req=0
audit=Counter()
summary={}
for d in sorted(root.iterdir()):
    saved=loads((d/'scores.json').read_bytes())
    rows=chain.from_iterable(loads(b.read_bytes())['rows'] for b in sorted((d/'batches').glob('*.json')))
    total=0
    for row,r,l in zip(rows,saved['rows'],labels,strict=True):
        assert row['problem']==r['problem']==l['id']
        if 'waves' in row:
            waves=row['waves'];c=waves[-1]['answerer']
            messages=[x['call'] for w in waves for x in (w['readers']+([{'call':w['answerer']}] if w['answerer'] else []))]
            bykey={(x['action'],x['seed']):x for x in row['generated_calls']}
            assert len(bykey)==len(messages)==len(row['generated_calls'])
            for call in messages:
                m=bykey.pop((call['action'],call['seed']))
                assert all(call[k]==m[k] for k in ('finish','cap','completion_tokens','prompt_tokens'))
                outcome=roundtrip(call,m)
                audit[outcome+'_'+('answerer' if call.get('action','').endswith(':answerer') else 'reader')]+=1
                if outcome=='alternate':print(d.name,outcome,'read' if call.get('action','').endswith(':answerer')==False else 'answer',m['finish'],m['completion_tokens'])
            ans=extract(c['text'],True,False)
        else:
            messages=[row['call']]
            ans=extract(row['call']['text'],False,d.name.startswith('thinking'))
        req+=len(messages)
        assert ans==row['answer'], (d.name,n,'parse')
        truths=set(norm(x) for x in l['answers'])
        em,f=em_f1(ans,truths)
        assert em==r['em'] and abs(f-r['f1'])<1e-14,(d.name,n,'score')
        assert row['cut']==any(m['finish']=='length' for m in messages)
        total+=em
        n+=1
    assert total==saved['correct']
    summary[d.name]=total
assert len(summary)==28 and n==8400 and req==126554
assert not any(k.startswith('unresolved') for k in audit),audit
print(dumps({'rows':n,'calls':req,'correct':summary,'token_roundtrip':dict(audit)}))
