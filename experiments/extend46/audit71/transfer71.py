"""Two-process rehearsal, synthetic-only. Fixture references are known in advance.

Model access is not required. Child receives synthetic cluster and label tables
via stdin after verification, never in its initial arguments or blind directory.
This tests order and module separation, not OS authorization or custody.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys,subprocess

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import stream71 as s

PIN="a34ef2a4adaacd8a6962d643c6950f6363f8e76e01fc8daaf211130fe784e552"
EXPECTED="b795291949f3e7b0a50db5bfbbfebd564be75960829d8a9e2f87608d6967c05a"


def child(pin):
    s.check(sys.flags.isolated and s.source()==PIN,'wrong scoring boundary')
    bad={'inventory66','one_wave','test_export67','swarm','torch','bound','export67','export70',
         'transformers','vllm','replay_edges','test_postseal67'}
    s.check(not bad.intersection(sys.modules),'fixture or generation import')
    meta=json.loads(sys.stdin.readline())
    root=meta.pop('root')
    s.check(s.digest(meta)==pin and meta['plan']['simulation'] is True,'unexpected review')
    s.check(meta['pins']['packet']=='36047025d3b7190e870ede4f53bca0b604555727b3d414141bcf2b0c7a1e2e5b',
            'scripted packet only')
    commitment=s.digest(meta['pins'])
    def request(kind):
        print(kind,commitment,flush=True)
        return json.loads(sys.stdin.readline())
    result=s.scripted(**meta,root=Path(root),load_clusters=lambda:request('clusters'),
                      load_labels=lambda:request('labels'))
    s.check(not bad.intersection(sys.modules) and result['schema']=='simulation67','boundary mismatch')
    print('complete',s.digest(result),flush=True)


def run():
    s.check(s.source()==PIN,'changed scoring code')
    sys.path.insert(0,str(D.parent/'audit70'))
    import export70 as x
    import test_export67 as f
    from test_postseal67 import demonstration
    u,review,_=f._example()
    data,clusters,labels=demonstration()
    packet=data.pop('packet')
    s.check(s.digest(packet)==data['pins']['packet'],'fixture mismatch')
    with TemporaryDirectory() as d:
        root=Path(d).resolve()
        raw,out=root/'raw',root/'out'
        for folder in (raw,out):folder.mkdir(mode=0o700)
        disk=s.packet70
        tickets=[s.digest(disk.a.save(raw,i,ref['key'],*pair,simulation=True))
                 for i,(ref,pair) in enumerate(zip(u['seals'],u['data'],strict=True))]
        read=disk.c.reader(raw,u['plan'],u['seals'],tickets,plan_pin=s.digest(u['plan']),
                        manifest_pin=s.digest(u['seals']),tickets_pin=s.digest(tickets),simulation=True)
        opts=f._pins(u,review)
        writer=disk.Writer(out,u['plan'],u['seals'],**opts,simulation=True)
        report=x.scripted(dict(u,data=read),**opts,emit=writer.emit)
        s.check(read.verify_all()==len(tickets) and report['packet']==data['pins']['packet'],'replay failed')
        commit=writer.finish(report)
        data['pins'].update(commit=commit,stream_source=PIN)
        pins=s.digest(data['pins'])
        pin=s.digest(data)
        command=[sys.executable,'-I','-B',str(Path(__file__).resolve()),'--child',pin]
        line=lambda obj:json.dumps(obj,separators=(',',':'))+'\n'
        blind=line(dict(data,root=str(out)))
        with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              text=True,encoding='utf-8') as proc:
            try:
                proc.stdin.write(blind)
                proc.stdin.flush()
                for kind,table in [('clusters',clusters),('labels',labels)]:
                    s.check(proc.stdout.readline().strip()==kind+' '+pins,'unexpected access order')
                    proc.stdin.write(line(table))
                    proc.stdin.flush()
                rest,_=proc.communicate(timeout=60)
                s.check(proc.returncode==0 and rest.strip()=='complete '+EXPECTED,'legacy disagreement')
            finally:
                if proc.poll() is None:proc.kill()
        # Damage the final block of a disposable synthetic copy only.
        last=out/disk.name(len(tickets)-1)
        last.write_bytes(last.read_bytes()[:-1])
        rejected=subprocess.run(command,input=blind,capture_output=True,text=True,encoding='utf-8',timeout=60)
        s.check(rejected.returncode!=0 and rejected.stdout=='' and 'invalid file type or length' in rejected.stderr,
                'corrupted release reached hidden tables')
        return dict(simulation=True,input_blocks=len(tickets),packet=report['packet'],scoring_source=PIN,
                    commit=commit,all_pins=pins,scored=EXPECTED,legacy_match=True,damaged_packet_requests=0)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--child':child(sys.argv[2])
    elif len(sys.argv)==1:print(json.dumps(run(),sort_keys=True))
    else:raise ValueError('unsupported invocation')
