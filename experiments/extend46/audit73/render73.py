"""CPU-only, synthetic diagnostic. Render the real two-role chat, never generate."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import base64,gzip,os,json,sys
D=Path(__file__).resolve().parent
J=D.parent
PINS={'runtime.py':'0e61f1c7b8b46de070c5109988cf783c9dfd29e3eed4a0d24453ab35d309f6a7',
      'engine.py':'f6a563e7f5ba7b130e995c0dc18bc7fab97fc766deba461bb56bfb616fd44dd0'}
REV=['c202236235762e1c871ad0ccb60c8ee5ba337b9a','42433e90dad95123ab87729fd7011e7110629556']
TOK=['5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42','3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81']

def wire(x):
    return (json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()


def data():
    import recipient73 as r
    import balanced72 as old
    made=[]
    def visit(q):
        assert not q.thinking and q.input_ids is None and q.system
        made.append((q.system,q.text))
        return len(q.text.encode())
    r.development(length=visit)
    assert len(made)==1728 and len({s for s,t in made})==1
    rows,_=old.produce()
    texts=set(t for s,t in made)
    assert len(texts)==180
    for k,cases in rows:
        assert cases['native'] in texts
        texts.update(t.replace('[MASK]',r.DECOY) for t in cases.values())
    return dict(system=made[0][0],texts=sorted(texts))


def offline():
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    from swarm import runtime
    from swarm.ours_a13 import QWEN
    from transformers import AutoTokenizer
    for n,h in PINS.items():
        f=Path(runtime.__file__).resolve().parent/n
        assert sha256(f.read_bytes()).hexdigest()==h
    raw=(D/'texts.json').read_bytes()
    payload=json.loads(raw)
    assert raw==wire(payload) and payload['texts']==sorted(set(payload['texts']))
    report=dict(payload=sha256(raw).hexdigest(),source=sha256(Path(__file__).read_bytes()).hexdigest(),
                pins=PINS,snapshots=[])
    roots=[Path(runtime.snapshot(QWEN)),
           Path('/workspace/.hf_home/hub/models--openbmb--MiniCPM5-2B/snapshots')/REV[1]]
    for root,rev,pin in zip(roots,REV,TOK,strict=True):
        assert root.name==rev and sha256((root/'tokenizer.json').read_bytes()).hexdigest()==pin
        tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
        lengths=[]
        seen=set()
        for text in payload['texts']:
            ids=runtime.prompt_ids(tok,text,False,system=payload['system'])
            assert all(type(k)==int for k in ids) and ids
            assert tuple(ids) not in seen
            seen.add(tuple(ids))
            lengths.append(len(ids))
        report['snapshots'].append(dict(revision=rev,tokenizer=pin,chat=sha256(wire(tok.chat_template)).hexdigest(),
                                        config=sha256((root/'tokenizer_config.json').read_bytes()).hexdigest(),
                                        unique=len(seen),lengths=lengths))
    sys.stdout.buffer.write(wire(report))


def check():
    import recipient73 as r
    import balanced72 as old
    payload=data()
    stats=json.loads((J/'evidence/audit73/chat_lengths.json').read_bytes())
    assert stats['pins']==PINS and stats['payload']==sha256(wire(payload)).hexdigest()
    assert stats['source']==sha256(Path(__file__).read_bytes()).hexdigest()
    rows,_=old.produce()
    report={}
    for rev,pin,record in zip(REV,TOK,stats['snapshots'],strict=True):
        assert (rev,pin)==(record['revision'],record['tokenizer'])
        lens=dict(zip(payload['texts'],record['lengths'],strict=True))
        assert len(lens)==record['unique'] and all(type(v)==int and v>0 for v in lens.values())
        def lookup(q):
            assert q.system==payload['system'] and q.input_ids is None and not q.thinking
            return lens[q.text]
        groups=r.development(length=lookup)
        proposed=Counter()
        for key,panel in groups.items():
            proposed[(key[-1],panel['length'])]+=1
            idx=key[-1]
            assert all(lookup(q)==panel['length'] for q in panel['native'])
            assert all(lookup(q)==panel['length'] for row in panel['cells'] for q in row)
        oldcounts=Counter()
        for i in range(0,len(rows),3):
            sub=rows[i:i+3]
            matched={lens[t.replace('[MASK]',r.DECOY)] for _,m in sub for t in m.values()}
            assert len(matched)==1
            oldcounts[(2 if sub[0][0]=='mediator' else 3,matched.pop())]+=1
        assert oldcounts==proposed and sum(proposed.values())==144
        report[rev]=dict(chat=record['chat'],unique=len(lens),groups=len(groups),
             by_wave={str(w):{str(n):count for (slot,n),count in proposed.items() if w==slot} for w in (2,3)})
    return dict(scope='Synthetic development requests. Full chat token counts only. No inference or predictions.',
                crossed=144*12,occlusion=144*15,snapshots=report)


if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['--payload']:
        raw=wire(data())
        print(sha256(raw).hexdigest(),base64.b64encode(gzip.compress(raw,mtime=0)).decode())
    elif sys.argv[1:]==['--offline']:offline()
    else:print(json.dumps(check(),sort_keys=True))
