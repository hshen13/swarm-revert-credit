"""Second CPU reconstruction on the three sealed development cells. No model calls."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json, string, re, os
J=Path('/workspace/arr_swarm/rounds/extend46')
R=Path('/dev/shm/arr_swarm_extend46')
D=J/'audit61'
PINS={
 'qwen-musique':'8454efbb2719ec79225c1eb45db0ff5996c1b109a7b30a6012423d8222fae228',
 'qwen-hotpot':'1ba459cc9e4bc5325ccd3211fa896d33379c8475abd86eefa1a15651d5194402',
 'mini-musique':'f032ede475e00723b80c6da744af581964dde3b22df872f91d241da3bc096e9b'}
def data(f,sig):
    b=f.read_bytes()
    assert sha256(b).hexdigest()==sig
    return json.loads(b)
def norm(s):
    de=''.join(c for c in s.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(?:the|an|a)\b',' ',de).split())
def answer(text):
    full=text.strip()
    if not full[:7].lower()=='answer:' or '\n' in full or '\r' in full:return None
    x=full[7:].strip()
    if not x:return None
    assert '</think>' not in x and '<|channel>' not in x
    return x.strip('*').strip() or None
def gold(ds,r,keys):
    if ds=='musique':
        p=J.parent/'clean_qa_20261221/plan/clean/dev.labels.jsonl'
        assert sha256(p.read_bytes()).hexdigest()==r['source_sha256'][0]
        rows=list(map(json.loads,p.read_bytes().splitlines()))
        assert [row['id'] for row in rows]==keys
        return [row['answers'] for row in rows]
    assert ds=='hotpot'
    import pyarrow.parquet as pq
    src=Path('/workspace/.hf_home/hub/datasets--hotpotqa--hotpot_qa/snapshots/1908d6afbbead072334abe2965f91bd2709910ab/distractor')
    needed=set(keys)
    v={}
    for i,pin in enumerate(r['source_sha256']):
        p=src/f'train-0000{i}-of-00002.parquet'
        h=sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
        assert h.hexdigest()==pin
        for batch in pq.ParquetFile(p).iter_batches(batch_size=2048,columns=['id','answer'],use_threads=False):
            for z in batch.to_pylist():
                key='hotpot:'+z['id']
                if key in needed:
                    assert key not in v
                    v[key]=[z['answer']]
    assert needed==set(v)
    return [v[k] for k in keys]
def verify(cell,sig):
    model,ds=cell.split('-')
    p=J/'cal47/dev'/(cell+'.json')
    r=data(p,sig)
    loc=R/'dev47'/cell
    receipt=data(loc/'receipt.json',r['receipt_sha256'])
    b=data(loc/'blind.json',r['blind_sha256'])
    plan=b['plan']
    assert receipt['passed'] and receipt['plan']==plan and receipt['blind_sha256']==r['blind_sha256']
    assert plan['role']=='dev' and not plan['labels_read'] and not plan['adapter']
    assert plan['dataset']==ds and plan['model']==model and plan['inputs_sha256']==r['inputs_sha256']
    assert (plan['reader_cap'],plan['answerer_cap'])==(64,32)
    rows=b['rows']
    assert len(rows)==50==len(r['observations'])
    keys=[row['problem'] for row in rows]
    assert len(set(keys))==50 and all(row['em'] is None and row['f1'] is None for row in rows)
    actions={(c['problem'],c['action']):c for c in b['calls']}
    assert len(actions)==len(b['calls'])
    chosen=[]
    cts=Counter()
    for row,k in zip(rows,keys,strict=True):
        last=row['waves'][-1]
        c=actions[k,'wave:'+str(last['wave'])+':answerer']
        assert c['text']==last['answerer']['text']
        pred=answer(c['text'])
        assert pred==row['answer'] and (pred is not None)==row['parsable']
        chosen.append((pred,c['finish']=='length'))
        cts.update(posts=len(last['board']),empty=int(not last['board']))
    # Reference access happens only after receipt, blind inventory and predictions agree.
    refs=gold(ds,r,keys)
    for (pred,cut),aliases,item in zip(chosen,refs,r['observations'],strict=True):
        hit=pred is not None and norm(pred) in set(map(norm,aliases))
        assert hit==item['em'] and item['final_cut']==cut
        cts.update(n=1,em=int(hit),cut=int(cut),unparsed=int(pred is None),
                   unparsed_cut=int(pred is None and cut),correct_cut=int(hit and cut))
    cts.update(requests=len(actions),length=sum(x['finish']=='length' for x in actions.values()))
    assert cts['em']==r['correct'] and cts['unparsed']==r['unparsable']
    assert cts['requests']==r['truncation']['all']['n'] and cts['length']==r['truncation']['all']['cut']
    assert cts['cut']==r['truncation']['final']['cut']
    passed=10<=cts['em']<=40 and 20*cts['cut']<50 and 20*cts['length']<cts['requests']
    assert passed==r['passed'] and p.with_suffix('.status').read_text().strip()==('pass' if passed else 'ineligible')
    assert sha256((loc/'blind.json').read_bytes()).hexdigest()==r['blind_sha256']
    return dict(report=sig,counts=cts,passed=passed)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==J
    dest=D/'calcheck.json'
    assert not dest.exists()
    results={name:verify(name,pin) for name,pin in PINS.items()}
    record=dict(script=sha256(Path(__file__).read_bytes()).hexdigest(),scope='Sealed 64/32 development runs only.',results=results)
    raw=(json.dumps(record,indent=2,sort_keys=True)+'\n').encode()
    with dest.open('xb') as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    print(sha256(raw).hexdigest(),results)
