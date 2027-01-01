"""CPU paired diagnostic. No MATCH inference or partial eight-arm report."""
from hashlib import sha256
from pathlib import Path
import importlib.util,json,os,sys
S=Path('/dev/shm/arr_swarm_extend46/ring81.NfE10Q/audit81/reassign81.py')
PIN='a71bc7b6c08d772a12f8b50f9fa947040b13f79d9fb206897cb2e8ad7d212eca'
def main(seed):
    assert __debug__ and seed in range(1,6) and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert S.is_file() and S.resolve()==S and sha256(S.read_bytes()).hexdigest()==PIN
    sp=importlib.util.spec_from_file_location('ring',S)
    src=importlib.util.module_from_spec(sp);sp.loader.exec_module(src)
    assert not (src.J/'STOP').exists()
    f=src.J/'audit61/groups8.py'
    assert f.resolve()==f and sha256(f.read_bytes()).hexdigest()==src.GPIN
    spec=importlib.util.spec_from_file_location('groups8',f)
    g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    assert Path.cwd()==g.W
    v,tasks,_=g.validate_runtime()
    from swarm.runtime import snapshot
    from transformers import AutoTokenizer
    prompts=v.PromptCheck(AutoTokenizer.from_pretrained(snapshot(v.BASE),local_files_only=True))
    shared={};runs={}
    for arm in ('S','SHUFFLE'):
        assert not (src.J/'STOP').exists()
        runs[f'{arm}-s{seed}']=src.run(arm,seed,g,v,tasks,prompts,shared)
    assert not (src.J/'STOP').exists()
    return dict(script=g.sha(Path(__file__)),engine=PIN,protocol=src.PLAN,training_only=True,seed=seed,groups=src.GPIN,
        runtime=g.RUNTIME,runs=runs,note='Only SHUFFLE applied the permutation. S is a fixed-trace calculation.')
if __name__=='__main__':print(json.dumps(main(int(sys.argv[1])),sort_keys=True,allow_nan=False))
