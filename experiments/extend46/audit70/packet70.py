"""Persist export70's ordered stream in a separate private directory.

One trusted writer, an immutable directory for reading, external pins. No
discovery, retries, label access, scoring or model code. The commit is NOT
a release authorization. Authorize its digest and the packet hash outside
this directory only after rechecking the source reader and replay receipt.
"""
from hashlib import sha256
from pathlib import Path
import gzip,sys,zlib

P=Path(__file__).resolve().parents[1]/'audit69'
if sha256((P/'custody69.py').read_bytes()).hexdigest()!='aabdaed83bcca968ef4c45475d76cb57f08f4f4761ec2e26b29f4b38978869c5':
    raise ValueError('changed custody module')
sys.path.insert(0,str(P))
import custody69 as c
from custody69 import archive as a,need,digest,wire

need(Path(c.__file__).resolve()==P/'custody69.py','wrong custody module')
EXPORT='436aa305ebe1ba578bdc9a56b74e1eef586835c4961a44e66e861ab641b78e70'
STREAM='1a0b0bff1484dbf959ceca0f177859202c90b4046420b60b23bbd494cdcfe985'
COMMIT='commit.json'


def name(i):
    return f'packet-{i:010d}.json.gz'


def _check(block,key,seal):
    need(type(block) is dict and set(block)=={'key','seal','rows','one'} and
         digest(block['key'])==key and block['seal']==seal and
         type(block['rows']) is type(block['one']) is list and
         len(block['rows'])==len(block['one'])>0,'wrong block binding')


class _Scope:
    def __init__(self,root,plan,seals,*,plan_pin,seals_pin,review_pin,simulation):
        self.root=a._path(root,0).parent
        c._private(self.root,directory=True)
        need(type(simulation) is bool and c._pin(review_pin) and type(seals) is list,'missing trust inputs')
        frozen=c._snapshot(plan,plan_pin)
        refs=c._snapshot(seals,seals_pin)
        # Use the same policy/seed, schedule, and manifest checks as custody69.
        # These are unique reference hashes, NOT authentication of archive tickets.
        c._order(frozen,refs,list(map(digest,refs)),simulation)
        self.refs=tuple((digest(x['key']),digest(x)) for x in refs)
        self.header=wire(dict(schema='scripted67' if simulation else 'replay67',plan=plan_pin,
                              manifest=seals_pin,review=review_pin,source=EXPORT))

    def _receipt(self,r):
        need(type(r) is dict and set(r)=={'header','count','source','packet'}
             and wire(r['header'])==self.header and r['source']==STREAM
             and type(r['count']) is int and r['count']==len(self.refs)
             and c._pin(r['packet']),'wrong export receipt')

    def _raw(self,i):
        t=self.tickets[i]
        if type(t) is bytes:t=a._obj(t)
        need(set(t)=={'size','raw','sha256'} and type(t['raw']) is int and t['raw']>0,'bad ticket')
        p=self.root/name(i)
        before=c._private(p,directory=False)
        data=a._get(p,t['size'])
        need(a.sha(data)==t['sha256'] and c._private(p,directory=False)==before,'packet member changed')
        decoder=zlib.decompressobj(31)
        buf=decoder.decompress(data,t['raw']+1)
        need(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
             and len(buf)==t['raw'],'truncated or concatenated gzip')
        _check(a._obj(buf),*self.refs[i])
        return buf

    def _verify(self,r,committed):
        self._receipt(r)
        n=len(self.refs)
        need(type(self.tickets) in (tuple,list) and len(self.tickets)==n,'incomplete export')
        files={name(i) for i in range(n)}
        if committed:files.add(COMMIT)
        stamp=c._private(self.root,directory=True)
        need({p.name for p in self.root.iterdir()}==files,'unexpected directory contents')
        h=sha256(b'{"blocks":[')
        for i in range(n):
            if i:h.update(b',')
            h.update(self._raw(i))
        h.update(b'],'+self.header[1:])
        need(h.hexdigest()==r['packet'] and c._private(self.root,directory=True)==stamp,
             'packet or directory changed')
        return stamp


class Writer(_Scope):
    """Pass emit to export70. On any error retain this directory, never resume it."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        need(not any(self.root.iterdir()),'new empty directory required')
        self.tickets=[]
        self._closed=False

    def emit(self,i,block):
        need(not self._closed,'closed stream')
        self._closed=True
        need(type(i) is int and i==len(self.tickets)<len(self.refs),'wrong block index')
        raw=wire(block)
        _check(a._obj(raw),*self.refs[i])
        member=gzip.compress(raw,compresslevel=9,mtime=0)
        a._put(self.root/name(i),member)
        a._sync_dir(self.root)
        self.tickets.append(dict(sha256=a.sha(member),size=len(member),raw=len(raw)))
        self._closed=False

    def finish(self,receipt):
        need(not self._closed,'closed stream')
        self._closed=True
        r=a._obj(wire(receipt))
        self._verify(r,False)
        data=wire(dict(schema=70,receipt=r,tickets=self.tickets))
        a._put(self.root/COMMIT,data)
        a._sync_dir(self.root)
        need(a._get(self.root/COMMIT,len(data))==data,'commit not durable')
        return a.sha(data)


class Reader(_Scope):
    """Validate the entire export before exposing a block. Verify again at handoff."""
    def __init__(self,*args,commit_pin,packet_pin,**kwargs):
        super().__init__(*args,**kwargs)
        need(c._pin(commit_pin) and c._pin(packet_pin),'external pins required')
        self._commit=commit_pin
        self._packet=packet_pin
        self._closed=False
        self._stamp=c._private(self.root,directory=True)
        self.verify_all()

    def _stable(self):
        need(c._private(self.root,directory=True)==self._stamp,'changed directory')

    def _metadata(self):
        p=self.root/COMMIT
        before=c._private(p,directory=False)
        size=p.lstat().st_size
        need(0<size<=2048+256*len(self.refs),'bad commit length')
        raw=a._get(p,size)
        need(a.sha(raw)==self._commit and c._private(p,directory=False)==before,'changed commit')
        doc=a._obj(raw)
        need(set(doc)=={'schema','receipt','tickets'} and doc['schema']==70 and
             doc['receipt']['packet']==self._packet,'wrong packet identity')
        return doc

    def verify_all(self):
        need(not self._closed,'invalid reader')
        self._closed=True
        self._stable()
        doc=self._metadata()
        need(type(doc['tickets']) is list,'bad tickets')
        self.tickets=tuple(map(wire,doc['tickets']))
        self._verify(doc['receipt'],True)
        self._metadata()
        self._stable()
        self._closed=False
        return len(self.refs)

    def __len__(self):
        return len(self.refs)

    def __call__(self,i):
        need(not self._closed,'invalid reader')
        self._closed=True
        self._stable()
        need(type(i) is int and 0<=i<len(self),
             'invalid address')
        out=a._obj(self._raw(i))
        self._stable()
        self._closed=False
        return out
