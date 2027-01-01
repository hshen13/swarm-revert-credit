"""Private byte accounting on the training host. Do not create any archive or emit file contents."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json,zlib,os,sys

J=Path('/workspace/arr_swarm/rounds/extend46')
R=Path('/dev/shm/arr_swarm_extend46')
BASE='6a679a0c2c16f067b64d3f7805b07e7f714773234ec2afd0b45914f655fb1cc7'
PIN='c4be752ada4f47ce665970431cd675e25d00c678970d5374f255568adad17f8f'

def pack(data):
    """Test file-local lossless compression and full decode, in memory only."""
    encoded=zlib.compress(data,6)
    d=zlib.decompressobj()
    assert d.decompress(encoded,len(data)+1)==data and d.eof and not d.unused_data and not d.unconsumed_tail
    return len(encoded)

def raw(p,h):
    assert p.is_file() and p.resolve()==p
    b=p.read_bytes()
    assert sha256(b).hexdigest()==h
    return b

def measure(scan):
    assert Path.cwd()==R/'fit50/musique' and os.environ['CUDA_VISIBLE_DEVICES']=='' and not (J/'STOP').exists()
    raw(J/'fit50/locked.sha256',BASE)
    base=json.loads(raw(scan,PIN))
    assert len(base['runs'])==35 and base['lock']==BASE
    out={}
    for k,item in base['runs'].items():
        ds,head=k.split('/')
        assert ds in ('wiki','musique') and not (J/'STOP').exists()
        proof=J/f'fit50/verified/{k}.json'
        doc=json.loads(raw(proof,item['receipt']))
        assert doc['dataset']==ds and doc['run']==head and not doc['review']
        skip={f'adapters/clean_train/{head}/update_8/{n}' for n in ('adapter_model.safetensors','adapter_config.json')}
        assert skip<=set(doc['files']) and len(doc['files'])==58
        before=Counter();after=Counter();n=0
        for name,h in sorted(doc['files'].items()):
            if name in skip:continue
            p=R/'fit50'/ds/name
            assert (R/'fit50'/ds) in p.parents and p.suffix in ('.json','.md')
            b=raw(p,h)
            cat=p.stem if p.stem in ('rollout','scores','advantages','summary') else 'other'
            before[cat]+=len(b)
            after[cat]+=pack(b)
            n+=1
        assert n==56 and before.total()+1254+item['logical']['weights']==doc['sizes']
        assert all(before[z]==item['logical'][z] for z in ('rollout','scores','advantages','summary'))
        assert sha256(proof.read_bytes()).hexdigest()==item['receipt']
        out[k]=dict(receipt=item['receipt'],files=n,plain=before,compressed=after)
    return dict(source=sha256(Path(__file__).read_bytes()).hexdigest(),scan=PIN,runs=out,zlib=zlib.ZLIB_RUNTIME_VERSION,
                scope='In-memory single-file zlib level 6 with full decode checks. No archives or host transfers of private examples.')

if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:raise ValueError('normal Python needed')
    print(json.dumps(measure(Path(sys.argv[1])),sort_keys=True))
