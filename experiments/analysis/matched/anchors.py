"""CPU-only comparison of archived prompt and completion digests. No gold answers."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json,sys

def get(path):return json.loads(path.read_bytes())
def sha(path):return sha256(path.read_bytes()).hexdigest()
def digest(obj):
    return sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def key(row):
    return tuple(row[k] for k in ['problem','prompt_sha256','prompt_tokens','temperature','thinking','action','cap','seed','adapter'])
def main(old):
    d=Path(__file__).resolve().parent/'out'
    assert get(d/'sealed.json')['generated']==sha(d/'generated.json')
    assert get(d/'receipt.json')['seal']==get(d/'sealed.json')
    manifest=get(d/'generated.json')
    paths=sorted((d/'batches').glob('*.json'))
    assert manifest['batches']==digest([sha(p) for p in paths])
    bank={}
    for p in paths:
        b=get(p)
        assert b['sha256']==digest(b['rows']) and not b['adapter_id']
        for r in b['rows']:
            assert key(r) not in bank
            bank[key(r)]=r
    assert len(bank)==20602
    assert sha(old/'blind_receipt.json')=='a76661971aad9d7ebcaf20cea00e60ebc9e99330f2ca9d1238a29c249a9d4aaa'
    assert sha(old/'generated.json')==get(old/'blind_receipt.json')['generated_sha256']
    assert sha(old/'matrix.json')=='3bc0a650f104ba2d13ddae8568a10603ada33d1bed8d0bbe80c8e83a4e415190'
    paths=sorted((old/'batches').glob('*.json'))
    assert get(old/'generated.json')['batch_sha256']==[sha(p) for p in paths]
    counts={a:Counter(n=0,completion_id_diffs=0,text_diffs=0) for a in ['F-GS','S','F-CS','empty']}
    for p in paths:
        data=get(p)
        if data['head']!='base':continue
        name,head,rule=data['cell'].split('__')
        if name=='base' and rule=='empty':a='empty'
        elif name!='base' and rule=='full':a=name.split('-s')[0]
        else:continue
        for orig in data['rows']:
            new=bank[key(orig)]
            counts[a].update(n=1,completion_id_diffs=int(orig['completion_ids']!=new['completion_ids']),
                             text_diffs=int(orig['text']!=new['text']))
    assert {a:c['n'] for a,c in counts.items()}=={'S':900,'F-CS':900,'F-GS':900,'empty':300}
    result=dict(identical_prompt_and_settings=3000,by_policy=counts,distinct=len(bank),
                length_ended=sum(r['finish']=='length' for r in bank.values()),
                old_generated=sha(old/'generated.json'),new_generated=sha(d/'generated.json'))
    (d/'anchors.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8',newline='\n')
    print('Checked 3,000 historical control prompts, seeds and completions.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('run without -O')
    main(Path(sys.argv[1]))
