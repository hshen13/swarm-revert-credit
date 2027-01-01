"""Offline checks for the full distribution. Use --extension-only to skip the older replay."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse, json, math, os, re, subprocess, sys, shutil, tempfile
if not __debug__:raise RuntimeError("Enable Python assertions")
R=Path(__file__).resolve().parent
E=R/'extension'
Q=E/'qa'
G=E/'game'
def sha(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def compare(x,y,path='root'):
    if isinstance(y,float):
        assert math.isfinite(x) and math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-12),path
    elif type(y)==dict:
        assert set(x)==set(y),(path,set(x)^set(y))
        for k,v in y.items():compare(x[k],v,path+'/'+k)
    elif type(y)==list:
        for i,(u,v) in enumerate(zip(x,y,strict=True)):compare(u,v,path+'/'+str(i))
    else: assert type(x)==type(y) and x==y,(path,x,y)
def run(where,*args,quiet=False):
    p=subprocess.run([sys.executable,'-B',*map(str,args)],cwd=where,
        env=dict(os.environ,PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',
                 PYTHONIOENCODING='utf-8',PYTHONHASHSEED='0',CUDA_VISIBLE_DEVICES='',
                 OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1'),
        text=True,encoding='utf8',capture_output=True)
    if p.returncode:sys.stderr.write(p.stdout[-1000:]+p.stderr[-4000:])
    p.check_returncode()
    if not quiet: print(p.stdout.strip(),flush=True)
    return p.stdout,p.stderr
def integrity():
    orig=read(E/'provenance.json')
    seen=set()
    for line in (R/'EXTENSION-SHA256SUMS').read_text('utf8').splitlines():
        digest,name=line.split('  ',1)
        p=R/name
        assert p.resolve()==p and p.is_relative_to(R) and name not in seen and sha(p)==digest,name
        seen.add(name)
    for name,v in orig['files'].items():assert sha(E/name)==v['published'],name
    legacy=read(R/'followup/code_provenance.json')
    for pinfile in (Q/'repair/pins.json',G/'pins.json'):
        for name,v in read(pinfile).items():
            assert sha(R/'followup'/name)==v['published_sha256']
            if name.endswith('.py'): assert legacy[name]==v
    print('Verified',len(seen),'distributed file digests and both dependency maps.',flush=True)
def tests():
    for d,n in [(G,16),(E/'extra',4)]:
        _,err=run(d,'-m','unittest','discover',quiet=True)
        assert re.search(r'Ran '+str(n)+r' tests ',err) and err.strip().endswith('OK'),err
        print(d.name,n,'synthetic tests passed')
    run(Q/'offline','test_offline.py')
    with tempfile.TemporaryDirectory() as td:
        stage=Path(td).resolve()/'qa'
        for n in read(Q/'repair/pins.json'):
            (stage/n).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(R/'followup'/n,stage/n)
        shutil.copytree(Q/'repair',stage/'repair')
        run(stage,'repair/patch.py','--apply',quiet=True)
        out,_=run(stage,'repair/test_repair.py','--reference',R/'interventions/residual/audit_branches.py',quiet=True)
        r=json.loads(out.splitlines()[-1])
        assert r['cpu']=='pass' and r['archived_comparison'] and r['weights']==999 and r['edits']==256
        print('Repair patch installed on a fresh copy. Checked',r['weights'],'synthetic weights and',r['edits'],'edits.')
def qa():
    def rec(n):return read(Q/'receipts'/(n+'.json'))
    b=read(Q/'audit_numeric.json')
    seal=rec('final_receipt')
    assert seal==b['seals'] and seal['n']==900 and seal['protocol']==sha(Q/'PLAN.md')
    assert seal['freeze']==read(E/'provenance.json')['original_qa_freeze']
    for key,n in [('training','training_receipt'),('blind','blind_receipt'),('verification','verify')]:
        assert seal[key]==sha(Q/'receipts'/(n+'.json'))
    tr,receipt,before,v=map(rec,['verify_training','training_receipt','blind_receipt','verify'])
    assert receipt['verification']==sha(Q/'receipts/verify_training.json') and receipt['freeze']==seal['freeze']
    assert tr['status']=='pass' and not tr['errors'] and tr['verified_rollouts']==1536
    assert tr['verified_optimizer_steps']==192 and tr['verified_updates']==24 and tr['complete_runs']==3
    assert before['verified_rows']==900 and not before['held_labels_opened']
    assert v['passed'] and v['full_held_inventory'] and v['all_held_generation_mtimes_before_scoring']
    assert v['n_questions']==900 and v['requests']==20512 and v['swarm_noncanonical_or_unverified']==1
    assert v['split_sha256']==tr['split_sha256']==b['control_sha256']['split']
    assert v['warnings']==seal['warnings'] and len(v['runs'])==3
    counts_by_seed=rec('token_counts')
    total=Counter()
    p=0
    effects=Counter()
    for arm in v['runs']:
        n=arm['arm']
        assert arm['generated_sha256']==before['runs'][n]['manifest_sha256']
        x=b['observations'][n]
        t=counts_by_seed[n]
        assert t['requests']==arm['requests'] and t['episodes']==len(x)
        assert t['noncanonical_reader']==t['reconciled']==t['noncanonical']==arm['swarm_noncanonical_or_unverified']
        assert len(x)==arm['n']==300 and arm['correct']==sum(y['em'] for y in x)
        assert sum(y['calls'] for y in x)==arm['requests']
        a=b['training'][n]
        ra=receipt['runs'][n]
        assert a['initial']==ra['first'] and len(ra['exports'])==7
        counts=Counter()
        for u,h in zip(a['updates'],tr['runs'][n]['updates'],strict=True):
            assert u['step']==h['step'] and h['optimizer_steps']==8 and h['rollouts']==64
            assert u['repair_counts']==h['credit']['repair_counts']
            assert h['zero_grad_steps']==u['zero_gradient_steps']
            assert u['rollout_tokens']==h['tokens']['prompt_tokens']+h['tokens']['completion_tokens']
            counts.update(u['repair_counts'])
            effects.update(u['direct_effects'])
            y=u['vs_revert']
            if y['status']=='matched':
                assert y['advantages']['unrelated_total']==0
                p+=1
                total['matched_advantages']+=y['advantages']['directly_affected']
            else:assert y['status']=='prior_weights_differ'
            total.update({k:u[k] for k in ('zero_gradient_steps','credit_tokens','rollout_tokens','extra_board_tokens')})
        assert counts==a['totals']==ra['repair_counts']
        total.update(counts)
    assert (p,total['matched_advantages'])==(4,20)
    assert [total[k] for k in ('edits','repaired_edits','changed_scores','zero_gradient_steps')]==[16402,1557,898,6]
    assert (effects['credit_decreases'],effects['credit_increases'],effects['sign_reversals'])==(573,325,317)
    assert total['credit_tokens']+total['rollout_tokens']==33044822 and total['extra_board_tokens']==1483104
    with tempfile.TemporaryDirectory() as d:
        out=Path(d)/'qa.json'
        run(Q/'offline','analyze.py',Q/'audit_numeric.json',R,out)
        new,old=read(out),read(Q/'analysis.json')
        assert new.pop('numpy') and old.pop('numpy')
        compare(new,old)
    print('QA passed. Recomputed estimates from 900 new rows, four adjusted tests, one descriptive comparison and all subset intervals.')
    print('Initial canonical token mismatch count:',v['swarm_noncanonical_or_unverified'])
    print('Private audit reports one alternative tokenization matching both saved length and digest, reader in seed 1.')
    print('Distributed evidence includes counts only. This check cannot be repeated from the scores alone.')

def game():
    run(G,'verify_learning.py')
    run(G,'posthoc.py')
    main,div=read(G/'results/analysis.json'),read(G/'division.json')
    code='import sys,json,os; from pathlib import Path; import division,analyze; root=Path(sys.argv[1]); print(json.dumps([analyze.analyze(root),division.run(root)],allow_nan=False))'
    s,_=run(E/'extra','-c',code,G,quiet=True)
    a,b=json.loads(s)
    compare(a,main)
    compare(b,div)
    assert len(main['tests'])==len(div['tests'])==8 and len(main['exploratory'])==19
    assert div['sensitivity']['no_display_overlap']['n']==50
    assert a['decision']==b['original_rule'] and a['tests']==b['original_tests']
    for label,report in [('Game',a),('Field diagnostics',b)]:
        print(label,'(percentage points, 95% interval, Holm p)')
        for k,u in report['tests'].items():
            print(f"{k} {u['estimate']*100:+.2f} [{100*u['ci95'][0]:.2f}, {100*u['ci95'][1]:.2f}] {u['p_holm']:.8g}")
    print('Game passed. Reproduced 21 profiles, both families of eight tests, 19 exploratory contrasts and subgroup results.')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extension-only',action='store_true')
    args=parser.parse_args()
    integrity()
    if not args.extension_only:run(R,'verify.py')
    tests()
    qa()
    game()
    times=read(E/'elapsed.json')
    dt=times['game']
    assert len(dt)==22 and dt['pilot']==30
    long=sum(v for k,v in dt.items() if k.startswith('long-'))
    assert long==5835 and sum(dt.values())-dt['pilot']-long==2767
    qa_total=sum(v['seconds'] for v in read(Q/'audit_numeric.json')['leases'])
    assert qa_total==11347 and times['qa_excluded_technical_attempt']==461
    print('GPU reservation seconds: QA 11347 + technical trial 461. Game 2767 short + 5835 long + 30 pilot.')
    print('PASS supplementary replay')
