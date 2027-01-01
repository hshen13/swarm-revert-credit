"""Offline token counts for synthetic A13 receiver requests. No model or scoring."""
from pathlib import Path
from collections import Counter
from itertools import product
from hashlib import sha256
import os,sys,json

D=Path(__file__).resolve().parent
def wire(x):
    return (json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode()

# Apply the fixed development codebook to every displayed name, including citations.
# Do not substitute adaptively per receiver. No model answers or reference answer files.
MASKS=['[MASK]','Bopado','Hideme','[NONE]']
def produce():
    import tokens72 as raw,re
    rows,_=raw.produce()
    import fixture as f
    names=f._layout(0)[0]
    record=json.loads((D.parent/'evidence/relay51/token_profile.json').read_bytes())
    assert sha256(Path(f.__file__).read_bytes()).hexdigest()==record['sources']['fixture.py']
    p=record['families'][0]['permutation']
    assert sorted(p)==list(range(len(names))) and names[p[11]]==MASKS[1]
    def codebook(s):
        assert names[11] not in s
        new=re.sub(r'\b[A-Z][a-z]{5}\b',lambda m:names[p[names.index(m[0])]] if m[0] in names else m[0],s)
        assert len(new.encode())==len(s.encode()) and MASKS[1] not in new
        return new
    requests=[(k,{c:codebook(t) for c,t in row.items()}) for k,row in rows]
    assert len(requests)==432
    for j in range(0,len(requests),3):
        for c in requests[j][1]:
            values={row[c] for _,row in requests[j:j+3]}
            assert len(values)==(1 if c=='neither' else 3)
    return requests,sorted(set(t for _,rr in requests for t in rr.values()))

def cpu(path):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
    from transformers import AutoTokenizer
    from swarm.runtime import snapshot
    from swarm.ours_a13 import QWEN
    sources=[Path(snapshot(QWEN)),Path('/workspace/.hf_home/hub/models--openbmb--MiniCPM5-2B/snapshots/42433e90dad95123ab87729fd7011e7110629556')]
    rev=['c202236235762e1c871ad0ccb60c8ee5ba337b9a','42433e90dad95123ab87729fd7011e7110629556']
    pins=['5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42','3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81']
    texts=json.loads(path.read_bytes())
    assert texts==sorted(set(texts)) and wire(texts)==path.read_bytes()
    assert all(m not in s and len(m)==6 for s in texts for m in MASKS[1:])
    info=dict(source=sha256(Path(__file__).read_bytes()).hexdigest(),texts=sha256(wire(texts)).hexdigest(),tokens=[])
    for p,r,h in zip(sources,rev,pins,strict=True):
        assert p.name==r and sha256((p/'tokenizer.json').read_bytes()).hexdigest()==h
        tok=AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False)
        lengths={}
        for mask in MASKS:
            variants=[s.replace(MASKS[0],mask) for s in texts]
            ids=tok(variants,add_special_tokens=False)['input_ids']
            assert tok.batch_decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)==variants
            lengths[mask]=list(map(len,ids))
        info['tokens'].append(dict(revision=r,sha256=h,lengths=lengths))
    sys.stdout.buffer.write(wire(info))

def compare():
    requested,texts=produce()
    rel=D.parent/'evidence'
    info=json.loads((rel/'audit72/balanced_lengths.json').read_bytes())
    assert info['source']==sha256(Path(__file__).read_bytes()).hexdigest()
    assert info['texts']==sha256(wire(texts)).hexdigest()
    base=json.loads((rel/'relay51/token_profile.json').read_bytes())['tokenizers']
    result={}
    for ref,row in zip(base,info['tokens'],strict=True):
        assert {k:row[k] for k in ref}==ref and set(row['lengths'])==set(MASKS)
        out={}
        for mask,vals in row['lengths'].items():
            m=dict(zip(texts,vals,strict=True))
            assert all(isinstance(v,int) and v>0 for v in vals)
            hist=Counter()
            per_role={}
            for role,rr in requested:
                a={cell:m[t] for cell,t in rr.items()}
                d=per_role.setdefault(role,Counter())
                native=a.pop('native')
                d['recipients']+=1
                d['equal_controls']+=int(len(set(a.values()))==1)
                d['equal_including_native']+=int(set(a.values())=={native})
                hist.update((i-native for i in a.values()))
            out[mask]=dict(by_role=per_role,control_minus_native={str(k):n for k,n in sorted(hist.items())})
        result[row['revision']]=out
    ok=[m for m in MASKS if all(v['equal_including_native']==v['recipients'] for x in result.values() for v in x[m]['by_role'].values())]
    return dict(coverage=len(requested),unique=len(texts),matched_both=ok,diagnostic=result,
        scope='Synthetic user texts only. No chat wrapper, weights, answer labels, predictions or model scores. Fixed development codebook. An unused nonce in place of a trigger is a decoy, not literal absence.')

if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['--payload']:
        import base64,gzip
        data=wire(produce()[1])
        print(sha256(data).hexdigest(),base64.b64encode(gzip.compress(data,mtime=0)).decode())
    elif sys.argv[1:]==['--offline']:cpu(D/'requests.json')
    else:print(json.dumps(compare(),sort_keys=True))
