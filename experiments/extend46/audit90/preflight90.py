"""On locked CPU-only workers, exercise the genuine exporter on private RAM copies.
Do not load data, claim LoRA activation or produce model predictions.
"""
from pathlib import Path
import hashlib,json,os,shutil,sys,tempfile
J=Path('/workspace/arr_swarm/rounds/extend46')
sys.path.insert(0,str(J/'relay54'))
import identity54 as ident


def check(model):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['HF_HUB_OFFLINE']=='1'
    from transformers import AutoTokenizer
    ds,expected={'qwen':('wiki','fit50/wiki'),'mini':('musique','mini50/mini')}[model]
    here=Path(__file__).resolve().parent
    ram=Path('/dev/shm/arr_swarm_extend46')
    root=Path.cwd()
    assert root==ram/expected and Path(os.environ['TMPDIR'])==ram/'tmp'
    assert shutil.disk_usage(ram).free>5*10**9
    pins=ident.read(here/'pins-wiki-s3.json')
    tok=AutoTokenizer.from_pretrained(ident.model_files(model),local_files_only=True,trust_remote_code=False)
    kw=dict(root=root,tokenizer=tok,model=model,dataset=ds)
    records=[ident.preflight(**kw)]
    print('base',model,records[0]['tokenizer']['stops'],ident.digest(records[0]),flush=True)
    if model=='qwen':
        from swarm.ours_a42 import qwen_serving_adapter
        receipts=J/'fit50/verified/wiki'
        assert set(pins)=={a+'-s3' for a in ('F-CS','S','R0','RD','F-GS','F-GP')}
        for ix,(run,pin) in enumerate(sorted(pins.items()),1):
            src=ident.source(root,receipts,run,receipt_sha256=pin)
            with tempfile.TemporaryDirectory(dir=ram/'tmp',prefix='export54-') as temp:
                tmp=Path(temp)
                for fn in (ident.CONFIG,ident.WEIGHT):
                    shutil.copyfile(src/fn,tmp/fn)
                out=qwen_serving_adapter(tmp)
                params=dict(**kw,mode='reader',receipts=receipts,run=run,receipt_sha256=pin,
                            export=out,adapter_id=ix)
                record=ident.preflight(**params)
                assert record==ident.preflight(**params)
                records.append(record)
                print(run,record['adapter']['proof']['tensors'],record['adapter_sha256'],flush=True)
        for key in ('adapter_sha256','source_adapter_sha256'):
            assert len({r[key] for r in records[1:]})==6
    summary=dict(scope='CPU only. Base files, tokenizer and serving export correspondence, no model execution.',
                 script=ident.file_sha(Path(__file__)),pins=ident.file_sha(here/'pins-wiki-s3.json'),records=records)
    data=(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    dst=here/f'preflight-{model}.json'
    if dst.exists():assert dst.read_bytes()==data
    else:
        with dst.open('xb') as f:f.write(data)
    print('report sha256',ident.file_sha(dst),flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('run without -O')
    check(sys.argv[1])
