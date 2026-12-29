"""Run read-only from the root of the original follow-up. No generated or reference strings are exported."""
import hashlib,json,random,re,string
if not __debug__:
    raise RuntimeError('Run without -O.')
from pathlib import Path
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def normalize(text):
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",text.lower().translate(str.maketrans("","",string.punctuation))).split())
labels=Path('plan/clean/held.labels.jsonl')
assert sha(labels)=='153bb6dd881cee2752d601aab8937b0398c39e108d0efe6bc599144cb95f91d2'
manifest=['215c45f4a32e70963ba5f9e348144b1121610d4a09d08a47c2eadf1595cced33','b9fc45c17b28ef99e85d7d2491a26efde9b8107b2a201bfedbd7dc8d66762efa','420b8ca0930a4a3da4a2104cff1f825bc502b51cefab682a3085fad5a8be897c']
golds=[json.loads(x) for x in labels.read_bytes().splitlines()]
assert len(golds)==300
obs={}
for seed,digest in enumerate(manifest,1):
    folder=Path('results/eval')/f'S-s{seed}'
    m=folder/'generated.json'
    assert sha(m)==digest
    files=sorted((folder/'batches').glob('*.json'))
    assert [sha(f) for f in files]==json.loads(m.read_bytes())['batch_sha256']
    all_rows=[row for f in files for row in json.loads(f.read_bytes())['rows']]
    for j,(row,g) in enumerate(zip(all_rows,golds,strict=True)):
        assert row['problem']==g['id'] and 'answers' not in row
        ans=set(map(normalize,g['answers']))
        for card in row['waves'][-1]['board']:
            key=(seed,g['id'],card['wave'],card['reader'])
            assert key not in obs
            obs[key]=[seed,j,card['wave'],int(normalize(card['value']) in ans)]
assert len(obs)==9094
sample=random.Random(20261224).sample(sorted(obs),600)
codes={}
for k in sample:
    v=obs[k]
    v[1]=codes.setdefault(v[1],len(codes))
assert len(codes)==250
print(json.dumps([obs[k] for k in sample],separators=(',',':')))
