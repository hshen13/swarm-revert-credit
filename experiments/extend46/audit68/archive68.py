"""Local pair storage for an already-authorized private directory, one writer.

Serialize each verified outer tape and supplement exactly once. This layer
provides integrity and commit ordering only. It cannot authenticate policy
activation, rerun a verifier, establish custody or provide confidentiality.
The external reviewer pins the ordered file tickets AND original inventory.
No lookup, retry, cleanup, generation, labels or scoring are performed here.
"""
from hashlib import sha256
from pathlib import Path
import gzip, json, os, stat, zlib

def need(test,why):
    if not test:raise ValueError(why)

def wire(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode()

def sha(data):
    return sha256(data).hexdigest()

def digest(obj):
    return sha(wire(obj))

def _obj(data):
    obj=json.loads(data)
    need(wire(obj)==data,'noncanonical private file')
    return obj

def _path(root,i):
    p=Path(root)
    need(type(i) is int and i>=0 and p.is_absolute() and p.resolve(strict=True)==p and p.is_dir(),
         'invalid path or block number')
    if os.name=='posix':
        s=p.stat()
        need(s.st_uid==os.geteuid() and s.st_mode&0o077==0,'private parent required')
    return p/f'block-{i:010d}'

def _seal(key,base,extra,simulation):
    need(type(simulation) is bool and type(key) is dict and set(key)=={'policy','plan','protocol','index'}
         and type(key['index']) is int and key['index']>=0 and key['protocol'] in ('natural','fixed'),
         'bad plan entry')
    need(set(base)==({'fixture','block'} if simulation else {'identity','block'}),'wrong archive type')
    if simulation:need(base['fixture']==key['policy'],'wrong mock policy')
    else:need(base['identity']['scripted'] is False,'wrong live identity')
    blob=base['block']
    h=digest(blob)
    meta=blob['meta']
    need((meta['policy_pin'],meta['plan'],meta['protocol'])==(key['policy'],key['plan'],key['protocol'])
         and extra['base']==h,'different policy, block or supplement')
    return dict(key=key,archive=digest(base),blob=h,extra=digest(extra))

def _put(p,data):
    fd=os.open(p,os.O_CREAT|os.O_WRONLY|os.O_EXCL|getattr(os,'O_BINARY',0),0o600)
    with os.fdopen(fd,'wb') as f:
        need(f.write(data)==len(data),'short write')
        f.flush()
        os.fsync(f.fileno())

def _sync_dir(p):
    if os.name=='posix':
        fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)

def _get(p,n):
    need(type(n) is int and n>0 and p.resolve(strict=True)==p,'invalid file')
    need(stat.S_ISREG(p.lstat().st_mode),'not a regular file')
    fd=os.open(p,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_BINARY',0))
    with os.fdopen(fd,'rb') as stream:
        s=os.fstat(fd)
        need(stat.S_ISREG(s.st_mode) and s.st_size==n and s.st_nlink==1,'invalid file type or length')
        data=stream.read(n+1)
        need(len(data)==n,'changed file length')
        return data

def save(root,i,key,base,extra,*,simulation):
    """Return a private ticket only after round-trip verification. Keep any failed directory."""
    folder=_path(root,i)
    receipt=_seal(key,base,extra,simulation)
    folder.mkdir(mode=0o700)
    _sync_dir(folder.parent)
    files={}
    for name,obj,ref in (('outer',base,'archive'),('supplement',extra,'extra')):
        data=wire(obj)
        need(sha(data)==receipt[ref],'input changed')
        member=gzip.compress(data,compresslevel=9,mtime=0)
        _put(folder/(name+'.json.gz'),member)
        files[name]=dict(size=len(member),raw=len(data),sha256=sha(member))
    ticket=_obj(wire(dict(schema=68,ordinal=i,simulation=simulation,receipt=receipt,files=files)))
    _sync_dir(folder)
    _put(folder/'commit.json',wire(ticket))
    _sync_dir(folder)
    read(root,i,receipt,ticket_pin=digest(ticket),simulation=simulation)
    return ticket

def read(root,i,receipt,*,ticket_pin,simulation):
    """Require externally pinned metadata, then expose only the two validated payloads."""
    folder=_path(root,i)
    need(folder.resolve(strict=True)==folder and folder.is_dir(),'missing directory')
    p=folder/'commit.json'
    n=p.lstat().st_size
    need(0<n<16384,'bad ticket length')
    meta=_get(p,n)
    need(sha(meta)==ticket_pin,'unreviewed ticket')
    ticket=_obj(meta)
    need(set(ticket)=={'schema','ordinal','simulation','receipt','files'} and ticket['schema']==68 and
         type(ticket['ordinal']) is int and ticket['ordinal']==i and ticket['simulation'] is simulation and
         digest(receipt)==digest(ticket['receipt']) and set(ticket['files'])=={'outer','supplement'},'ticket mismatch')
    need({z.name for z in folder.iterdir()}=={'commit.json','outer.json.gz','supplement.json.gz'},'unexpected sidecar')
    def open_member(name,ref):
        entry=ticket['files'][name]
        raw=entry['raw']
        need(type(raw) is int and raw>0,'invalid member size')
        data=_get(folder/(name+'.json.gz'),entry['size'])
        need(sha(data)==entry['sha256'],'compressed member changed')
        reader=zlib.decompressobj(31)
        buf=reader.decompress(data,raw+1)
        need(reader.eof and not reader.unused_data and not reader.unconsumed_tail and
             len(buf)==raw and sha(buf)==receipt[ref],'incomplete or mismatched archive')
        return _obj(buf)
    base=open_member('outer','archive')
    extra=open_member('supplement','extra')
    need(digest(_seal(receipt['key'],base,extra,simulation))==digest(receipt),'changed binding')
    return base,extra
