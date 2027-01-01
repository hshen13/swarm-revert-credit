"""Offline activation checks. Only run.sh can start the queued pilot.
'prepare' checks local files with CUDA disabled and never performs inference.
"""
from pathlib import Path
from collections import Counter
from contextlib import contextmanager
import hashlib,json,os,sys,time,shutil,subprocess,tempfile
import verify,supplement

D=Path(__file__).resolve().parent
J=D.parent
R=Path('/dev/shm/arr_swarm_extend46')
W=R/'fit50/wiki'
P=J/'fit50/verified/wiki'
OUT=D/'trial'
RAM=R/'pilot58'
RUN='RD-s1'
ID=5
PIN='8019f3d7ce467add676a5c6cf15feebacfa8caaa1ed7300ca017effe5ce5b7d1'
EXTRA='ddf574803136c8e94e06d0d7faab0e3e519f58d9837fa4df86d190d15a57e3ea'
STAGES=('hf','hf_repeat','serve')
LABELS=(*STAGES[:2],'identity',*verify.SERVE)
TIMES=(720,720,1500)
check=verify.check
i=verify.ident
digest=verify.digest

def sha(p):
    return hashlib.sha256(i.regular(p).read_bytes()).hexdigest()

def put(p,obj):
    """Exclusive publication. Preserve dictionary order for stage and HF pairs."""
    raw=(json.dumps(obj,ensure_ascii=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    check(len(raw)<512*1024,'unexpected output size')
    with p.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return sha(p)

def inputs():
    m=i.read(J/'relay55/qwen.json')['manifest']
    verify._manifest(m)
    check(digest(supplement.policy())==EXTRA,'additional policy drift')
    profile,=[a for a in i.read(J/'relay54/preflight-qwen.json')['records'] if a['run']==RUN]
    check(profile['adapter']['adapter_id']==ID and profile['adapter']['receipt_sha256']==PIN
          and profile['runtime_sha256']==i.RUNTIMES['qwen','wiki'],'profile identity drift')
    return m,profile

def anchor():
    m,p=inputs()
    return dict(schema=1,run=RUN,receipt=PIN,profile=digest(p),manifest=digest(m),stages=list(STAGES),
        labels=list(LABELS),policy=verify.POLICY,supplement=EXTRA,lock=sha(D/'inputs.sha256'),
        code=sha(Path(__file__)),limits=list(TIMES),pilot_only=True)

def location():
    check(__debug__ and J==Path('/workspace/arr_swarm/rounds/extend46') and Path.cwd()==W
          and Path(os.environ['TMPDIR'])==R/'tmp','wrong worker location')
    check(all(os.environ.get(k)=='1' for k in ['TRANSFORMERS_OFFLINE','HF_HUB_OFFLINE']),
          'offline mode required')
    check(not (J/'STOP').exists(),'project paused')
    check(shutil.disk_usage(J).free>40_420_000_000 and shutil.disk_usage(R).free>8_589_934_592,'low disk')
    subprocess.run(['sha256sum','-c','--quiet','relay58/inputs.sha256','fit50/locked.sha256',
        'relay54/cpu.sha256','relay55/native.sha256'],cwd=J,check=True)
    subprocess.run(['sha256sum','-c','--quiet','runtime.sha256'],check=True)

def predecessor():
    for task in ('wiki50','cal50','rest50'):
        check(i.regular(J/'queue'/(task+'.exit')).read_text().strip()=='0'
              and not (J/'queue'/(task+'.running')).exists(),'previous controller not complete')
    subprocess.run(['sha256sum','-c','--quiet','fit50/wiki.done','cal47/dev47.done','fit50/rest.done'],
                   cwd=J,check=True)

def locked():
    # Verify the inherited handles, never open the shared GPU lock here.
    for fd,target in [(8,J/'owner.lock'),(9,Path('/workspace/arr_shared/gpu.lock'))]:
        check(os.path.samestat(os.fstat(fd),target.stat()),'wrong ticket descriptor')
        info=Path(f'/proc/self/fdinfo/{fd}').read_text()
        check(any('FLOCK' in r and 'WRITE' in r for r in info.splitlines() if r.startswith('lock:')),
              'ticket does not hold exclusive lock')

@contextmanager
def staged():
    from swarm.ours_a42 import qwen_serving_adapter
    source=i.source(W,P,RUN,receipt_sha256=PIN)
    with tempfile.TemporaryDirectory(prefix='pilot58-',dir=R/'tmp') as tmp:
        path=Path(tmp)
        for f in (i.WEIGHT,i.CONFIG):shutil.copyfile(source/f,path/f)
        export=qwen_serving_adapter(path)
        check(export==path/'vllm','not an isolated export')
        yield export
        check(source==i.source(W,P,RUN,receipt_sha256=PIN),'source changed')

def prepare():
    location()
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    import worker
    m,p=inputs()
    ctx=worker._prepare(W,P,RUN,PIN)
    check(ctx.manifest==m and worker.c.POLICY==verify.POLICY,'probe drift')
    with staged() as export:
        actual=i.preflight(root=W,tokenizer=ctx.tokenizer,receipts=P,run=RUN,mode='reader',
                     export=export,adapter_id=ID,model='qwen',dataset='wiki',receipt_sha256=PIN)
        check(actual==p,'unexpected preflight')
    check(digest(m)==verify.MANIFEST and len(m)==64,'manifest')
    size=sum(x['completion_tokens'] for x in m)
    prompts=sum(x['prompt_tokens']*x['completion_tokens']+x['completion_tokens']*(x['completion_tokens']-1)//2 for x in m)
    check((size,prompts)==(221,31252),'cost drift')
    return dict(scope='CPU preflight only. No HF/vLLM inference or numerical qualification.',
        anchor=anchor(),export=p['adapter_sha256'],map=p['adapter']['proof']['tensor_map_sha256'],
        tensors=p['adapter']['proof']['tensors'],requests=len(m),roles=dict(Counter(x['role'] for x in m)),
        hf_forwards=4*len(m),vllm_requests=len(verify.SERVE)*size,vllm_input_tokens=len(verify.SERVE)*prompts)

def validate(m,p,records):
    check(tuple(records)==LABELS,'missing or unordered results')
    a={}
    runs={}
    for name in STAGES[:2]:
        ordered=dict(hf=records[name],identity=records['identity'])
        ordered.update({k:records[k] for k in verify.SERVE})
        a[name]=verify.audit(m,p,ordered)
        for k,z in records[name]['runs'].items():runs[k+('_repeat' if name=='hf_repeat' else '')]=z
    runs.update({k:records[k]['rows'] for k in verify.SERVE})
    a['supplement']=supplement.audit(m,runs,manifest_sha256=verify.MANIFEST)
    check(a['supplement']['policy_sha256']==EXTRA,'wrong supplementary decision rule')
    verdicts=[x['status'] for x in a.values()]
    check(all(v in ('pass','fail','inconclusive') for v in verdicts),'unknown outcome')
    verdict='fail' if 'fail' in verdicts else 'inconclusive' if 'inconclusive' in verdicts else 'pass'
    check(all(x['passed']==(x['status']=='pass') for x in a.values()),'contradictory decisions')
    return dict(status=verdict,passed=verdict=='pass',reports=a,records_sha256=digest(records))

def trial_input():
    check(i.read(OUT/'start.json')==anchor(),'uncommitted trial')
    check(not (OUT/'seal.json').exists(),'already sealed')

def part(stage):
    locked()
    location()
    predecessor()
    trial_input()
    import worker
    expected=[stage] if stage!='serve' else list(LABELS[2:])
    put(OUT/(stage+'.begin.json'),dict(pid=os.getpid(),start_ns=time.time_ns(),stage=stage))
    def record(label,obj):
        if stage=='hf_repeat' and label=='hf':label='hf_repeat'
        check(expected and expected.pop(0)==label,'out of order')
        put(OUT/(label+'.json'),obj)
    if stage=='serve':
        with staged() as export:worker.serve(W,P,RUN,PIN,export,ID,record)
    else:worker.hf(W,P,RUN,PIN,record)
    check(not expected,'incomplete worker')
    put(OUT/(stage+'.end.json'),dict(pid=os.getpid(),end_ns=time.time_ns(),stage=stage))

def ticket():
    locked()
    location()
    predecessor()
    trial_input()
    for stage,limit in zip(STAGES,TIMES,strict=True):
        locked()
        location()
        with (RAM/(stage+'.log')).open('xb') as f:
            proc=subprocess.run(['timeout','-k','20s',str(limit)+'s',sys.executable,'-Bu',
                 str(Path(__file__).resolve()),stage],stdin=subprocess.DEVNULL,stdout=f,
                 stderr=subprocess.STDOUT,pass_fds=(8,9))
        put(OUT/(stage+'.exit.json'),dict(status=proc.returncode,stage=stage))
        proc.check_returncode()
    locked()
    location()
    trial_input()

def reconstruct():
    check(i.read(OUT/'start.json')==anchor(),'anchor mismatch')
    stamps=[]
    seen=set()
    for k in STAGES:
        begin,end,rc=(i.read(OUT/f'{k}.{tag}.json') for tag in ['begin','end','exit'])
        check(begin['stage']==end['stage']==rc['stage']==k and rc['status']==0,'stage not complete')
        check(begin['pid']==end['pid'] and begin['pid'] not in seen,'no independent stage')
        seen.add(begin['pid'])
        stamps.extend([begin['start_ns'],end['end_ns']])
    check(all(x<y for x,y in zip(stamps,stamps[1:])),'overlapping stages')
    records={k:i.read(OUT/(k+'.json')) for k in LABELS}
    return validate(*inputs(),records)

def finalize(rc):
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU seal only')
    check(not (OUT/'seal.json').exists(),'preserve trial')
    status='execution_error'
    if rc==0:
        try:
            location()
            predecessor()
            result=reconstruct()
            put(OUT/'result.json',result)
            status=result['status']
        except Exception as ex:
            put(OUT/'audit_error.json',dict(kind=type(ex).__name__))
    files={p.name:sha(p) for p in sorted(OUT.iterdir())}
    logs={p.name:sha(p) for p in sorted(RAM.glob('*.log'))}
    seal=dict(status=status,exit=rc,files=files,log_hashes=logs)
    print('sealed',status,put(OUT/'seal.json',seal),flush=True)
    return status

def review():
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU review only')
    location()
    s=i.read(OUT/'seal.json')
    check(s['files']=={p.name:sha(p) for p in OUT.iterdir() if p.name!='seal.json'},'file inventory changed')
    check(s['log_hashes']=={p.name:sha(p) for p in RAM.glob('*.log')},'log inventory changed')
    if s['status']!='execution_error':
        result=reconstruct()
        check(s['exit']==0 and s['status']==result['status'] and i.read(OUT/'result.json')==result,
              'independent recheck differs')
    print('reviewed',s['status'],sha(OUT/'seal.json'))
    return s['status']

def main(mode,*args):
    if mode=='prepare':
        result=prepare()
        if args:
            check(args==('commit',),'unexpected action')
            print('preflight',put(D/'prepared.json',result))
        else:check(result==i.read(D/'prepared.json'),'preflight changed')
        print('ready for queue checks',digest(result),flush=True)
    elif mode=='start':
        location()
        predecessor()
        check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and i.read(D/'prepared.json')['anchor']==anchor(),'wrong pin')
        put(OUT/'start.json',anchor())
    elif mode=='ticket':ticket()
    elif mode in STAGES:part(mode)
    elif mode=='seal':return 0 if finalize(int(args[0]))=='pass' else 1
    elif mode=='review':return 0 if review()=='pass' else 1
    else:raise ValueError('unsupported mode')
    return 0
if __name__=='__main__':sys.exit(main(*sys.argv[1:]))
