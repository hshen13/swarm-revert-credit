"""Local cross-check on the first six committed batches or an accepted full MuSiQue run."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys
D=Path(__file__).resolve().parent
J=D.parent
E=J/'evidence'
def h(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def check(head='R0-s1',partial=True):
    if not __debug__:raise RuntimeError('assertions required')
    assert head in {a+'-s'+s for a in ('S','R0','RD','F-CS') for s in '12345'}
    f=E/'audit61'/('rescue-musique-'+head+('-u6' if partial else '')+'.json')
    r=read(f)
    assert r['head']==head and r['partial']==partial and r['script']==h(D/'rescue.py')
    if partial:
        assert h(f)=='42de7f3c406121ed8eae65cba6fd366302fecb92025e3f7eaa3cb849154ac413'
        assert r['proof']=='2cb0c3d72dfb7a419b8bf6826d78248adc4387d5f77507d837e391cdf20e9132'
    else:
        ref=E/'fit50/verified/musique'/(head+'.json')
        assert r['proof']==h(ref) and read(ref)['caps']==[64,32] and read(ref)['runtime']==r['runtime']
        if head=='R0-s1':
            assert read(E/'audit61/rescue-musique-R0-s1-u6.json')['steps']==r['steps'][:6]
    assert r['runtime']=='8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9'
    assert len(r['steps'])==(6 if partial else 8)
    totals,other=Counter(),Counter()
    for i,x in enumerate(r['steps'],1):
        p=E/'audit50'/f'shadow-musique-{head}-{i}.json'
        b=read(p)
        assert h(p)==x['shadow'] and b['source']==x['summary'] and b['step']==i
        assert b['head']==head and b['runtime']==r['runtime'] and b['dataset']=='musique'
        assert b['training_only'] and b['script']==h(J/'audit50/shadow.py')
        if not partial:assert x['summary']==read(ref)['files'][f'results/clean_train/{head}/update_{i}/summary.json']
        z=Counter(x['counts'])
        for k in ('roots','hard_cascades','roots_with_insertion','inserted','saved_original_descendants','roots_with_rescue'):
            assert b['counts'][k]==z[k]
        assert z['hard_cascades']-z['fully_restored_roots']==b['counts']['repaired_cascades']
        assert z['saved_direct']+z['saved_indirect']==z['saved_original_descendants']
        assert z['saved_direct']>=max(z['saved_via_third_reader'],z['saved_with_root_value'])
        totals.update(z)
        other.update(physical=b['physical'],**{k:x['changed'] for k,x in b['contrasts'].items()})
    assert totals==Counter(r['totals'])
    for k,n in totals.items():
        assert 0<=r['questions'][k]<=r['board_and_root'][k]<=n
    c=Counter(r['baseline'])
    for k in ('roots','hard_cascades','hard_lost','joint','descendants_with_insertion','saved_direct','saved_indirect'):
        assert c[k]==totals[k]
    assert c['hard_lost']==c['no_insert']+c['descendants_with_insertion']
    assert c['descendants_with_insertion']==sum(c[k] for k in ('self_only','wrong_wave_only','other_value','normalized_only','saved_direct','saved_indirect'))
    print(head,len(r['steps']),'updates',dict(totals),dict(other),'questions with rescue',r['questions'].get('roots_with_rescue',0))
if __name__=='__main__':
    if len(sys.argv)==1:check()
    elif len(sys.argv)==2:check(sys.argv[1],False)
    else:raise ValueError('no argument for frozen interim check or one head for full review')
