"""Build fresh, sealed worktrees for a uniform offline training reward."""
from pathlib import Path
import hashlib, json, sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cal47'))
from tune_fit import read_tree, once, encode, sha
SOURCE={
 'wiki':('fit','fa7f7cb6117ed8b6925dbcdc3046bdbc1eae5e745f0e8f94d74c0ecca4c25884'),
 'musique':('fit47','693c65934627e36066e67f7487bbe29d9eae452cadddc469cd58aee8d0c25d8f'),
 'hotpot':('fit47','7a5288e962b55e932b1708ed8d40dfbbb72697d68a6a045fe58967d5c600c6c9'),
}
W=Path('/dev/shm/arr_swarm_extend46')

AUDIT='''    check(paths[0]=="trainer_forward48" and prompts.tokenizer is not None, "teacher scoring requires tokenizer")
    fields(data["scorer_stack"], base=BASE,backend="trainer_forward48",policy="current",
           temperature=1.,padding="right",training=False,no_grad=True,
           suffix="ANSWER: alias",generated_tokens=0)
    teacher=data["trainer_calls"]
    check(len(teacher)==len(logps) and all(teacher), "missing training answer groups")
    calls=[c for group in teacher for c in group]
    fields(data, prompt_tokens=sum(c["prompt_tokens"] for c in calls),
           completion_tokens=sum(c["completion_tokens"] for c in calls), cached_prompt_tokens=0, load_seconds=0)
    check(math.isfinite(data["gpu_seconds"]) and data["gpu_seconds"] >= 0 and
          data["gpu_seconds"]==data["wall_seconds"], "invalid timing")
    order=lambda i:calls[i]["prompt_tokens"]+calls[i]["completion_tokens"]
    remaining=sorted(range(len(calls)),key=order,reverse=True)
    for batch in data["microbatches"]:
        check(remaining,"excess teacher batch")
        size=min(8,max(1,3584//order(remaining[0])))
        check(remaining[:size]==batch, "wrong teacher batch")
        remaining=remaining[size:]
    check(not remaining,"unscored training answers")
'''

TOKENS='''        prefix=prompts.encode(policy_text(q, board, final=True))
        for group, call, value in zip(groups, teacher[index], vals, strict=True):
            suffix = prompts.tokenizer.encode("ANSWER: " + group[0], add_special_tokens=False)
            h=hashlib.sha256(json.dumps([prefix,suffix],separators=(",",":")).encode()).hexdigest()
            fields(call,prompt_tokens=len(prefix),completion_tokens=len(suffix),inputs_sha256=h)
            ts=call["tokens"]
            check(0<len(ts)==len(suffix) and all(math.isfinite(t) and t<=1e-6 for t in ts)
                  and math.fsum(ts)==value,"teacher-forced likelihood mismatch")
'''

def audit(s):
    a=s.index('    check(paths[0] == "compiled_vllm"')
    b=s.index('    rule = "s_sync_except_binary"',a)
    s=s[:a]+AUDIT+s[b:]
    a=s.index('        if prompts.tokenizer and paths[0] == "compiled_vllm":')
    b=s.index('        index += 1',a)
    s=s[:a]+TOKENS+s[b:]
    assert 'compiled_vllm' not in s
    return s

def prepare(ds):
    source,pin=SOURCE[ds]
    src=W/source/ds
    dst=W/'fit48'/ds
    assert dst.resolve()==dst and not dst.exists()
    files,h=read_tree(src)
    assert h==pin and not any(k.startswith(('adapters/','results/clean_train/','checks/')) for k in files)
    ver='train/verify_train.py'
    learn='code/swarm/learning46.py'
    teacher='code/swarm/teacher48.py'
    assert teacher not in files and b'QWEN, GEMMA = stage_c.BASES' in files['code/swarm/ours_a13.py']
    changed={teacher:(HERE/'teacher48.py').read_bytes(),ver:audit(files[ver].decode()).encode(),
      learn:once(files[learn].decode(),'from .ours_a25_train import score_board_queries',
                 'from .teacher48 import score_board_queries').encode()}
    for path,raw in changed.items():compile(raw,path,'exec')
    manifest=dict(schema=1,backend='trainer_forward48',dataset=ds,source_runtime=h,
        installer=sha(Path(__file__).read_bytes()),changed={k:dict(before=sha(files[k]) if k in files else None,
        after=sha(b)) for k,b in changed.items()})
    files.update(changed)
    files['plan/restart48.json']=encode(manifest)
    for name,raw in files.items():
        f=dst/name
        assert f.resolve()==f and dst in f.parents
        f.parent.mkdir(parents=True,exist_ok=True)
        with f.open('xb') as stream:stream.write(raw)
    with (dst/'runtime.sha256').open('xb') as f:
        f.write(''.join(f"{sha(b)}  {k}\n" for k,b in sorted(files.items())).encode())
    check,digest=read_tree(dst)
    assert files==check and read_tree(src)[1]==pin
    print('built',ds,len(files),digest,flush=True)

if __name__=='__main__':
    assert __debug__
    for ds in sys.argv[1:]:prepare(ds)
