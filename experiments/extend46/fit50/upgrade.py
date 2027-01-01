"""Build fresh, sealed worktrees for a uniform offline training reward."""
from pathlib import Path
import hashlib, json, sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cal47'))
from tune_fit import read_tree, once, encode, sha
SOURCE={
 'wiki':'27a4dd101633fa7a16bd237d37938b62373f38751526c1a1e8317fbe217019ee',
 'musique':'65bdd6a1850c74069de943179846ef8b986684521fd262aa21f074ca7b80fec9',
 'hotpot':'d8d16d90e0decd4eaef10f3f78b4c4d3037757b08b3eaf7c622f16ef3b0d56d3',
}
W=Path('/dev/shm/arr_swarm_extend46')

def audit(s):
    assert s.count('trainer_forward48')==2
    s=s.replace('trainer_forward48','trainer_union50')
    s=once(s,'    calls=[c for group in teacher for c in group]',
            '    calls=verify_union(arm,rows,tasks,prompts,data)')
    s=once(s,'def board_credit(',(HERE/'audit_union.py').read_text()+'\n\ndef board_credit(')
    return s

def trainer(s):
    s=once(s,'from .teacher48 import score_board_queries','from .teacher50 import union_score')
    a=s.index('    if arm in PAIR:',s.index('def score('))
    b=s.index('    logs = scored["log_scores"]',a)
    assert s[a:b].count('score_board_queries(')==1
    s=s[:a]+('    (queries, boards, edits, shared, traces, extra), scored = union_score(\n'
             '        arm, tokenizer, trainer, rows, items, export, folder)\n')+s[b:]
    return once(s,'require(cached["arm"] == arm','require("union_sha256" in cached["scoring"] and cached["arm"] == arm')

def prepare(ds):
    pin=SOURCE[ds]
    src=W/'fit48'/ds
    dst=W/'fit50'/ds
    assert dst.resolve()==dst and not dst.exists()
    files,h=read_tree(src)
    assert h==pin and not any(k.startswith(('adapters/','results/clean_train/','checks/')) for k in files)
    ver='train/verify_train.py'
    learn='code/swarm/learning46.py'
    teacher='code/swarm/teacher50.py'
    assert teacher not in files and b'QWEN, GEMMA = stage_c.BASES' in files['code/swarm/ours_a13.py']
    changed={teacher:(HERE/'teacher50.py').read_bytes(),ver:audit(files[ver].decode()).encode(),
             learn:trainer(files[learn].decode()).encode()}
    for path,raw in changed.items():compile(raw,path,'exec')
    manifest=dict(schema=1,backend='trainer_union50',dataset=ds,source_runtime=h,
        installer=sha(Path(__file__).read_bytes()),changed={k:dict(before=sha(files[k]) if k in files else None,
        after=sha(b)) for k,b in changed.items()})
    files.update(changed)
    files['plan/restart50.json']=encode(manifest)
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
