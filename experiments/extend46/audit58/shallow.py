"""Development check of a single-wave descendant ablation. No model calls.
Keep downstream posts beyond wave t+1 unchanged, even if orphaned.
"""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,sys,zlib,subprocess,tempfile
D=Path(__file__).resolve().parent
J=D.parent
sys.path.insert(0,str(J/'audit52'))
import relay_agreement as old
from paths import dependents

def one_wave(row,index):
    board=row['waves'][-1]['board']
    if index is None:return board
    root=board[index]
    t=root['wave']
    reduced=[x for j,x in enumerate(board) if j!=index]
    waves={x['wave']:x['readers'] for x in row['waves']}
    def keep(y):
        if y['wave']!=t+1:return True
        writer,=[r for r in waves[t+1] if r['reader']==y['reader']]
        def parent(x):return x['wave']==t and x['reader']!=y['reader'] and x['value'] in writer['triggers']
        return not parent(root) or any(map(parent,reduced))
    return [y for y in reduced if keep(y)]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def examine(out,seal,private):
    data=old.read_bytes(out/'seal.json',seal)
    keys=json.loads((private/'keys.json').read_bytes())
    refpath=J/'audit52/scripted_agreement.json'
    ref=json.loads(refpath.read_bytes())
    assert ref['seal']==seal
    groups=defaultdict(lambda:defaultdict(Counter))
    for batch in data['index']:
        start=batch['start']
        buf=zlib.decompress((out/f'{start:04}.z').read_bytes())
        assert hashlib.sha256(buf).hexdigest()==batch['sha256']
        rows=json.loads(buf)
        for i,row in enumerate(rows['factual']):
            key=keys[start+i]
            b=row['waves'][-1]['board']
            assert key['id']==row['problem'] and key['terminal']==b[-1]['reader'] and b[-1]['wave']==3
            lost=dependents(b,row['waves'])
            slots={x['reader']:j for j,x in enumerate(b) if x['wave']==1}
            for arm in ('drop_primary','drop_backup','drop_first_accepted'):
                actual=rows[arm][i]
                slot,=actual['audit52']['suppressed']
                root=slots.get(slot)
                shallow=one_wave(row,root)
                full=[x for j,x in enumerate(b) if j!=root and j not in lost[root]]
                assert shallow==[x for j,x in enumerate(b) if j!=root and (x['wave']!=2 or j not in lost[root])]
                kept=b[-1] in shallow
                deep=b[-1] in full
                obs=b[-1] in actual['waves'][-1]['board']
                assert kept and deep<=kept
                groups[key['kind']][arm].update(n=1,root=root is not None,shallow=kept,hard=deep,scripted=obs,
                    extra_loss=kept and not deep,shallow_false_keep=kept and not obs,
                    shallow_false_loss=not kept and obs,hard_false_keep=deep and not obs,
                    hard_false_loss=not deep and obs)
    assert set(groups)==set(ref['by_kind'])
    for k,arms in groups.items():
        for arm,counts in arms.items():
            before=ref['by_kind'][k][arm]
            for m in ('n','root','hard','scripted','hard_false_keep','hard_false_loss'):assert counts[m]==before[m]
            assert counts['extra_loss']==counts['shallow_false_keep']-counts['hard_false_keep']+counts['hard_false_loss']
        print(k,dict(arms['drop_primary']))
    return dict(scope='Scripted development only. Static final-post retention vs rule-based rerun.',
        script=sha(Path(__file__)),paths=sha(D/'paths.py'),ref=sha(refpath),seal=seal,by_kind=groups)

def main():
    assert __debug__
    with tempfile.TemporaryDirectory() as t:
        public,private,out=(Path(t)/x for x in ('public','private','out'))
        proof=old.prepare(public,private)['commitment']
        seal=subprocess.check_output([sys.executable,'-B',str(J/'relay52/scripted.py'),str(public),str(out),
                                      proof['input_sha256']],text=True,cwd=public).strip()
        ref=old.read_bytes(J/'relay52/SMOKE.json','d772d29bcd2d0a7d4daaca5c925dccf1b829b5a565b75153e188c4da712f69da')
        assert seal==ref['seal'] and old.grade(out,seal,private,proof)==ref['counts']
        res=examine(out,seal,private)
    dest=D/'shallow.json'
    raw=(json.dumps(res,sort_keys=True,indent=2)+'\n').encode()
    if dest.exists():assert dest.read_bytes()==raw
    else:
        with dest.open('xb') as f:f.write(raw)
    print(sha(dest))
if __name__=='__main__':main()
