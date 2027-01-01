"""Create an isolated worker tree with the historic trainer. Only the data interface and audit dimensions change."""
from pathlib import Path
import sys,json,hashlib,shutil
D=Path(__file__).resolve().parent
Q=D.parent.parent/'clean_qa_20261221'
SHM=(Path(__import__('os').environ['EWR_SCRATCH'])/'fit36')
PINS={'hotpot':'3aba88005f2966eb444ad2966f1e8ee9777240c01f96daabfb4a81dd121bbbdd','wiki':'6d4f5e812604011ff56e8f791845d99fae87a5a65da34b3ae8af0fd6f146f018'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def store(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert p.read_bytes()==b,p
    else:p.write_bytes(b)
def change(s,old,new):
    assert old in s,old
    return s.replace(old,new)
def customize(ds):
    plan=D/'stratified'/ds/'plan/clean'
    manifest=plan/'split_audit.json'
    assert sha(manifest)==PINS[ds]
    info=json.loads(manifest.read_bytes())
    out=SHM/ds
    assert ds in PINS and out.resolve()==out
    src=Q/'code/swarm/clean_train.py'
    assert sha(src)=='6020cc7f338f9f3b824f695254dd4c9237b63da45a038dd28191db368405b805'
    train=src.read_text()
    train=change(train,'Clean MuSiQue experiment','Target transfer experiment')
    train=change(train,'RAW = ROOT / "data/raw/musique_train.jsonl"',
          'RAW = ROOT / "plan/clean/train.inputs.jsonl"\nLAB = ROOT / "plan/clean/train.labels.jsonl"')
    train=change(train,'k.startswith("musique:")',f'k.startswith("{ds}:")')
    train=train[:train.index('    selected, found = set(ids)')]+'''    selected, found = set(ids), {}
    with path.open(encoding="utf8") as f, LAB.open(encoding="utf8") as labels:
        for k, line, label in zip(ids,f,labels,strict=True):
            q,g=json.loads(line),json.loads(label)
            require(set(q)=={"id","question","evidence"} and set(g)=={"id","answers"} and
                    k==q["id"]==g["id"] and k not in found, "Input/label mismatch")
            aliases=tuple(g["answers"])
            require(len(aliases)==1 and isinstance(aliases[0],str) and aliases[0].strip(), "Missing gold")
            problem=Problem(k,"T1","train",q["question"],aliases,tuple(q["evidence"]),supporting=(),reference=None)
            require(not problem.policy_input().supporting,"Support flags forbidden")
            found[k]=problem
'''+train[train.index('    require(set(found) == selected'):]
    train=change(train,'ADAPTER_TEST, RAW]','ADAPTER_TEST, RAW, LAB]')
    train=change(train,'    train = split_keys(read(split_path))',f'''    require(digest(split_path)=="{info["files_sha256"]["split.json"]}" and
            digest(RAW)=="{info["files_sha256"]["train.inputs.jsonl"]}" and
            digest(LAB)=="{info["files_sha256"]["train.labels.jsonl"]}", "Split changed")
    train = split_keys(read(split_path))''')
    v=Q/'train/verify_train.py'
    assert sha(v)=='40327cbf4ade77352849aa3e6eb4bb9830db2decbab43dc0d06373f123550f47'
    verify=v.read_text()
    verify=change(verify,'921212c8d059671acf78cfa71b2c8830dff61dee8194d8eef2b3bafcef22c6a2',info['order'])
    verify=verify[:verify.index('    for values in audit["checks"]')]+f'''    check(file_sha(PLAN/"split_audit.json")=="{PINS[ds]}", "sample receipt")
    checks=read(PLAN/"overlap.json")
    check(checks["checks"]==len(checks["tests"])==26 and not any(any(t.values()) for t in checks["tests"].values()),"split leakage")
'''+verify[verify.index('    inputs, labels = PLAN'):]
    verify=change(verify,'"data/raw/musique_train.jsonl"','"plan/clean/train.inputs.jsonl", "plan/clean/train.labels.jsonl"')
    verify=verify[:verify.index('    check(inputs_sha[files[-1]]')]+verify[verify.index('    check(read(Path(files[-2]))'):]
    verify=change(verify,'read(Path(files[-2]))','read(Path(files[-3]))')
    for f,t in [('== 18:', '== 9:'),('expected_runs=18','expected_runs=9'),('complete_runs"] < 18','complete_runs"] < 9'),('(144, 1152, 9216, 45)','(72, 576, 4608, 9)')]:verify=change(verify,f,t)
    for name,code in [('code/swarm/clean_train.py',train),('train/verify_train.py',verify)]:
        s=change(code,', "BL-SHARP", "BL-CCPO", "BL-LEAD-8")',')')
        compile(s,name,'exec')
        store(out/name,s.encode())
    for p in (Q/'code/swarm').glob('*.py'):
        if p!=src:store(out/p.relative_to(Q),p.read_bytes())
    for name in ['plan/models.json','plan/a27_models.json','plan/train_v4pp.json','plan/smoke_v4pp.json','results/adapter_a42/qwen35_9b/summary.json']:
        store(out/name,(Q/name).read_bytes())
    for name in ['split.json','split_audit.json','train.inputs.jsonl','train.labels.jsonl']:
        store(out/'plan/clean'/name,(plan/name).read_bytes())
    store(out/'plan/clean/overlap.json',(D/'stratified/overlap.json').read_bytes())
    for p in (Q/'plan/rubrics').glob('*.json'):store(out/p.relative_to(Q),p.read_bytes())
    paths=[*out.glob('code/swarm/*.py'),*out.glob('plan/**/*.json*'),out/'train/verify_train.py',out/'results/adapter_a42/qwen35_9b/summary.json']
    store(D/ds/'runtime.sha256',''.join(sha(f)+'  '+str(f.relative_to(out))+'\n' for f in sorted(paths)).encode())
    print(ds,len(paths),sha(D/ds/'runtime.sha256'))
if __name__=='__main__':
    for ds in PINS:customize(ds)
