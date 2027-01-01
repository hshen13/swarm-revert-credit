"""Create a fresh work tree with local script pins. No inference, network or data access."""
import argparse
from hashlib import sha256
from pathlib import Path
import json

C=Path(__file__).resolve().parent
Q=C/'qa'
T=Q/'qa36'
def main():
    if not __debug__:raise RuntimeError('Enable assertions.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path,help='new parent directory for qa and team')
    out=parser.parse_args().directory.resolve()
    provenance=json.loads((C/'sources.json').read_bytes())
    selected=[]
    for folder in (Q,T,C/'team',C/'checks'):
        selected.extend(p for p in folder.iterdir() if p.name not in {'call_counts.py','sensitivity.py','train_counts.py'} and p.suffix in {'.py','.sh','.md'})
    selected.extend(Q.glob('*-index.json'))
    selected.append(Q/'inputs/prior.json')
    selected.extend(T.glob('*/runtime.sha256'))
    out.mkdir(parents=True,exist_ok=False)
    for p in selected:
        b=p.read_bytes()
        assert sha256(b).hexdigest()==provenance[p.relative_to(C.parent).as_posix()]['released']
        dst=out/p.relative_to(C)
        dst.parent.mkdir(exist_ok=True,parents=True)
        dst.write_bytes(b)
    for p in (Q/'freeze.sha256',Q/'team.sha256',Q/'follow.sha256',T/'train.sha256',T/'evaluation.sha256'):
        assert sha256(p.read_bytes()).hexdigest()==provenance[p.relative_to(C.parent).as_posix()]['released']
        dest=out/p.relative_to(C)
        rows=[]
        for line in p.read_text('utf8').splitlines():
            original,n=line.split('  ')
            item=dest.parent/n
            if item.exists():
                rec=provenance[(p.parent/n).relative_to(C.parent).as_posix()]
                assert rec['original']==original
                original=rec['released']
            rows.append(original+'  '+n+'\n')
        dest.write_bytes(''.join(rows).encode())
    assert not (out/'qa/out').exists() and not (out/'qa/qa36/completed.sha256').exists()
    print('Prepared fresh source tree with local script digests.')
if __name__=='__main__':main()
