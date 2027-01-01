"""Read-only CPU verification of a fixed inventory of committed updates.

Use a private temporary projection. Only copy the current checkpoint that
the trainer can remove during the scan. Reject any change to prior commits.
"""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json,os,re,shutil,subprocess,sys

R=Path('/dev/shm/arr_swarm_extend46')
J=Path('/workspace/arr_swarm/rounds/extend46')
W=R/'fit50/musique'
T=Path('results/clean_train')
A=Path('adapters/clean_train')
RUNTIME='8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9'
VER='14b9af506c94ad5af5a9c50c36c3a9b6a20d9963fa7c442212f44a08f8712810'

def h(p):
    s=sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):s.update(buf)
    return s.hexdigest()

def committed(root):
    docs=sorted((root/T).glob('*/update_*/summary.json'))
    assert docs and not list((root/T).glob('*/update_*/summary.json.gz'))
    rows={p.relative_to(root):h(p) for p in docs}
    assert all(re.fullmatch(r'results/clean_train/(F-CS|S|RD|R0|MATCH|SHUFFLE|F-GS|F-GP)-s[1-5]/update_[1-8]/summary.json',str(p)) for p in rows)
    return rows

def record(out,epoch,rows):
    data=''.join(f'{v}  {k}\n' for k,v in sorted(rows.items())).encode()
    with (out/f'{epoch}.sha256').open('xb') as f:f.write(data)
    print(epoch,len(rows),sha256(data).hexdigest(),flush=True)

def check_sources(src):
    assert h(src/'runtime.sha256')==RUNTIME and h(src/'train/verify_train.py')==VER
    subprocess.run(['sha256sum','-c','--quiet','runtime.sha256'],cwd=src,check=True)

def project(src,tmp,rows):
    heads={}
    for rel in rows:
        assert (src/rel).resolve()==src/rel
        heads.setdefault(rel.parts[2],[]).append(int(rel.parts[3].split('_')[1]))
    assert sum(len(steps)<8 for steps in heads.values())<=1
    (tmp/T).mkdir(parents=True)
    (tmp/A).mkdir(parents=True)
    def link(rel):
        p=src/rel
        assert p.exists() and p.resolve()==p
        (tmp/rel).symlink_to(p,target_is_directory=p.is_dir())
    for fixed in ('code','plan','train','runtime.sha256','results/adapter_a42'):link(fixed)
    total=0
    for name,steps in sorted(heads.items()):
        assert sorted(steps)==list(range(1,len(steps)+1))
        for d in (T,A):(tmp/d/name).mkdir()
        link(T/name/'config.json')
        for step in sorted(steps):
            folder=f'update_{step}'
            link(T/name/folder)
            obj=json.loads((src/T/name/folder/'summary.json').read_bytes())
            assert obj['step']==step and obj['arm']+'-s'+str(obj['seed_index'])==name
            dest=A/name/folder
            if step<len(steps) or step==8:
                link(dest)
                continue
            files=obj['checkpoint']
            assert set(files)=={'adapter_config.json','adapter_model.safetensors','optimizer.pt'}
            (tmp/dest).mkdir()
            for entry,pin in sorted(files.items()):
                p=src/dest/entry
                assert p.is_file() and p.resolve()==p
                size=p.stat().st_size
                assert size>0 and shutil.disk_usage(tmp).free>size+6442450944
                new=tmp/dest/entry
                with p.open('rb') as f,new.open('xb') as g:shutil.copyfileobj(f,g,2**20)
                assert new.stat().st_size==size and h(new)==pin
                total+=size
    assert committed(tmp)==rows and committed(src)==rows
    return total

def compare(report,diag,cost,rows):
    assert report['status'] in ('pass','incomplete') and not report['errors'] and not report['review']
    assert report['verifier_sha256']==VER
    assert all(x['episodes']==x['exact_including_logprobs']==64 for x in report['initial_pairs'].values())
    for k,a in cost.items():
        assert all(diag['runs'][k][field]==val for field,val in a.items())
    assert set(cost)==set(diag['runs'])
    n=report['verified_updates']
    assert n==sum(v['steps'] for v in cost.values())==len(rows)
    assert report['verified_rollouts']==64*n and report['verified_optimizer_steps']==8*n
    assert report['retokenized_factual_prompts']>0
    for rel,pin in rows.items():
        head,i=rel.parts[2:4]
        assert report['runs'][head]['updates'][int(i.split('_')[1])-1]['summary_sha256']==pin
    print({k:report[k] for k in ('status','complete_runs','verified_updates','verified_rollouts',
          'verified_optimizer_steps','retokenized_factual_prompts','errors','review')})
    print('pairs',len(report['initial_pairs']),'committed',{k:v['steps'] for k,v in cost.items()})

def main(out):
    assert __debug__ and Path.cwd()==W and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert out.resolve()==out and out.parent==R and out.name.startswith('mu70.') and out.is_dir()
    assert out.stat().st_mode&0o077==0 and not (J/'STOP').exists()
    os.umask(0o077)
    check_sources(W)
    rows=committed(W)
    record(out,'pre',rows)
    with TemporaryDirectory(prefix='private-',dir=out) as dirname:
        tmp=Path(dirname)/'fit50/musique'
        copied=project(W,tmp,rows)
        check_sources(tmp)
        print('temporary bytes copied',copied,flush=True)
        def run(log,*args):
            with (out/log).open('xb') as f:
                return subprocess.run([sys.executable,'-Bu',*args],cwd=tmp,stdout=f,check=False).returncode
        rc=run('verify.log','train/verify_train.py','--out',out/'report.json')
        print('verifier rc',rc,flush=True)
        assert rc in (0,2)
        after=committed(tmp)
        record(out,'post',after)
        assert rows==after
        assert run('diagnose.log',J/'fit50/diagnose50.py','--worker',tmp,'--audit',out/'report.json',
                   '--allow-partial','--out',out/'diag.json')==0
        assert run('cost.log',J/'audit50/cost.py')==0
        tail=committed(tmp)
        record(out,'tail',tail)
        assert tail==rows
        check_sources(tmp)
        current=committed(W)
        assert all(current.get(p)==v for p,v in rows.items())
        record(out,'live_after',current)
        print('new commits after snapshot',len(current)-len(rows))
        read=lambda n:json.loads((out/n).read_bytes())
        costs=dict((k,json.loads(v)) for k,v in (line.split(' ',1) for line in (out/'cost.log').read_text().splitlines()))
        compare(read('report.json'),read('diag.json'),costs,rows)
        for f in ('report.json','diag.json','cost.log'):print(f,h(out/f))

if __name__=='__main__':
    main(Path(sys.argv[1]))
