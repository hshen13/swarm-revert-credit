"""CPU smoke test or optional reconstruction using local public inputs and fitted models."""
from pathlib import Path
import os
import json
import shutil
import subprocess
import sys
import tempfile
from provision import (ROOT, SOURCE, CODE, TMP, FREEZE, SPLIT, ORDER, IN_SHA, ANS_SHA, REV,
                       SPLIT_SHA, POLICIES, read, sha, adapter, verify, guard, require)

DIST = CODE.parents[1]


def smoke():
    """Exercise the pruned parent runtime on a fictional task. No held data."""
    from swarm.ours_a12 import resident_engine, select_adapter
    from swarm.ours_a42 import qwen_serving_adapter
    from swarm.ours_a13_relay import episode
    from swarm.ours_v4_stage_a import VALUE_PLAN
    from swarm.runtime import MODEL_CATALOG
    from swarm.scoring import score, qa_normalize
    from run_eval import BASE, load_inputs
    from clean_io import checkpoint_digest
    from run import worker, seal_and_score
    from selfcheck import checks
    assert MODEL_CATALOG[BASE]['revision'] == REV
    plan = read(VALUE_PLAN)
    assert (plan['reader_cap'], plan['answerer_cap'], plan['max_reader_waves'],
            plan['requested_cache_block_size']) == (32, 16, 4, 16)
    split = read(SOURCE / 'evidence/split_audit.json')
    assert split['ids_sha256']['held'] == ORDER
    for path, want in [('held.inputs.jsonl', IN_SHA), ('held.labels.jsonl', ANS_SHA), ('split.json', SPLIT_SHA)]:
        assert split['files_sha256'][path] == want
    checks()


def environment(cpu):
    hf = Path(os.environ.get('HF_HOME', SOURCE/'.hf_home')).expanduser().resolve()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0', HF_HOME=str(hf),
               PYTHONPATH=os.pathsep.join(map(str, (SOURCE/'code', SOURCE/'eval'))),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_XET='1',
               VLLM_WORKER_MULTIPROC_METHOD='spawn', VLLM_USE_FLASHINFER_SAMPLER='0',
               VLLM_USE_V2_MODEL_RUNNER='0', VLLM_ENABLE_V1_MULTIPROCESSING='1',
               VLLM_BATCH_INVARIANT='0', VLLM_TUNED_CONFIG_FOLDER=str(SOURCE/'profile04'),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8',
               NUMPY_MADVISE_HUGEPAGE='0', PYTHONUTF8='1')
    if cpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    if TMP.is_dir():
        for key, child in [('XDG_CACHE_HOME','cache'),('TRITON_CACHE_DIR','triton'),
                           ('TORCHINDUCTOR_CACHE_DIR','inductor'),('VLLM_CACHE_ROOT','vllm')]:
            env[key] = str(TMP / child)
        env['TMPDIR'] = str(TMP)
    return env


def call(script, *args, cpu=True, cwd=ROOT):
    subprocess.run([sys.executable, '-B', str(CODE / script), *args], check=True,
                   cwd=cwd, env=environment(cpu))


def prepare(regenerated):
    """Bind a fresh private run to its own adapters before the first prediction."""
    guard()
    require(not FREEZE.exists() and not Path('results').exists(), "work already staged")
    from clean_io import checkpoint_digest
    from swarm.ours_a42 import qwen_serving_adapter
    from swarm.runtime import snapshot
    from run_eval import BASE
    from types import SimpleNamespace
    from run_eval import load_inputs
    require((snapshot(BASE)/'tokenizer.json').is_file(), 'install the pinned model locally')
    for name, digest in [(SPLIT, SPLIT_SHA), ('plan/clean/held.inputs.jsonl', IN_SHA)]:
        require(sha(SOURCE/name) == digest, 'split or input file differs')
        Path(name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(SOURCE/name, name)
    role, _, items = load_inputs(SimpleNamespace(split=Path(SPLIT), dev=False, limit=None))
    require(role == 'held' and len(items) == 300, 'expected 300 held questions')
    actual, exported = {}, {}
    if regenerated:
        receipt = read(SOURCE/'results/blind_receipt.json')
        require(receipt['complete_arms'] == 28 and not receipt['held_labels_opened'], 'unverified parent run')
    else:
        receipt = read(SOURCE/'evidence/blind_receipt.json')
    for name in POLICIES[1:]:
        actual[name] = checkpoint_digest(adapter(name))
        ref = receipt['runs'][name]
        if regenerated:
            plan = SOURCE / 'results/eval' / name / 'plan.json'
            require(sha(plan) == ref['plan_sha256'], 'parent evaluation plan')
            v = read(plan)
            require(v['adapter'] == actual[name] and v['arm'] == name and v['revision'] == REV
                    and v['split_sha256'] == SPLIT_SHA and v['ids'] == [i.id for i in items], 'adapter mismatch')
        else:
            require(actual[name] == read(CODE/'checkpoints.json')[name], 'archived checkpoint mismatch')
        with tempfile.TemporaryDirectory(dir=TMP) as folder:
            for filename in actual[name]:
                shutil.copyfile(adapter(name)/filename, Path(folder)/filename)
            serving = checkpoint_digest(qwen_serving_adapter(Path(folder)))
            require(serving['adapter_config.json'] == actual[name]['adapter_config.json'], 'changed config')
            exported[name] = [ref['plan_sha256'], serving['adapter_model.safetensors']]
    if not regenerated:
        require(exported == read(CODE / 'weights.json'), 'archived export mismatch')
    for name, obj in [('weights.json', exported), ('checkpoints.json', actual),
                      ('binding.json', dict(regenerated=regenerated))]:
        Path(name).write_text(json.dumps(obj,sort_keys=True),encoding='utf8')
    deps = [p for p in CODE.iterdir() if p.is_file()] + list((SOURCE/'code/swarm').glob('*.py'))
    deps += [SOURCE/'eval/run_eval.py', SOURCE/'eval/clean_io.py']
    deps += list((SOURCE/'plan').glob('*.json')) + list((SOURCE/'profile04').glob('*.json'))
    deps += [ROOT/n for n in (SPLIT,'plan/clean/held.inputs.jsonl','weights.json','checkpoints.json','binding.json')]
    with FREEZE.open('x',encoding='utf8',newline='\n') as f:
        for p in sorted(deps):
            require(p.resolve() == p, 'unexpected symlink')
            f.write(f'{sha(p)}  {p.relative_to(DIST).as_posix()}\n')
    verify()
    print("Runtime frozen. Regenerated checkpoint binding:", regenerated)


def main():
    if not __debug__:
        raise RuntimeError('Do not disable assertions.')
    if sys.argv[1:] == ['check']:
        call('portable.py','_synthetic',cwd=SOURCE)
        return
    if sys.argv[1:] == ['_synthetic']:
        smoke()
        return
    if sys.argv[1:] not in (['stage'], ['stage','--regenerated'], ['gpu'], ['audit']):
        raise SystemExit('check | stage [--regenerated] | gpu | audit')
    import fcntl
    os.umask(0o077)
    os.environ.update(environment(False))
    sys.path[:0] = [str(SOURCE/'code'),str(SOURCE/'eval')]
    if sys.argv[1] == 'stage':
        ROOT.mkdir(mode=0o700)
        TMP.mkdir(mode=0o700)
    os.chdir(ROOT)
    guard()
    with Path('.owner').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='stage':
            prepare('--regenerated' in sys.argv)
            call('selfcheck.py')
            return
        verify()
        if sys.argv[1]=='gpu':
            call('selfcheck.py')
            for name in POLICIES:
                if len(list((ROOT/'results/batches'/name).glob('*.json.gz'))) < 300:
                    call('run.py','gpu',name,cpu=False)
        else:
            call('run.py','audit')
        verify()


if __name__ == '__main__':
    main()
