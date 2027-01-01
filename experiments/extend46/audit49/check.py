"""Offline consistency checks for anonymous aggregates. Requires no server or raw text."""
from pathlib import Path
import json,hashlib
here=Path(__file__).resolve().parent
e=here.parent/'evidence'
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
if not __debug__:raise ValueError("run without -O")
p=e/'audit49/exposure.json'
f=e/'audit49/wiki-R0-s1.json'
w=e/'audit49/wiki-R0-s1-wave2.json'
assert [h(p),h(f),h(w)]==[
    '36d394595a8a65a5ead506357c673861386354d06367e045fec2540df2906c29',
    '86fc850f71cd5b131aa89cfc8e0c278fa970036a20c72cbb0266ebf4132c0a5b',
    'd4de60b6dba50ab31787d5c632df62c21d2c284fd49d3702a14c0f4dcd7e11ca']
x,r,b=map(load,(p,f,w))
assert h(here/'exposure.py')==x['script']==r['support']
assert h(here/'frontier.py')==r['script'] and h(here/'wave2b.py')==b['script']
assert h(f)==b['source'] and x['training_manifest']==h(e/'fit48/locked.sha256')
receipt=e/'fit48/verified/wiki/R0-s1.json'
assert h(receipt)==b['receipts_sha256']==r['receipt']==x['complete_receipt']
z=load(receipt)
assert z['backend']=='trainer_forward48' and not z['review'] and z['rollouts']==512
assert z['runtime']+'  /dev/shm/arr_swarm_extend46/fit48/wiki/runtime.sha256' in (e/'fit48/locked.sha256').read_text().splitlines()
for ds,records in x['ceilings'].items():
    assert records['dev']['inputs']==load(e/'dev'/('qwen-'+ds+'.json'))['inputs_sha256']
    for split,c in records.items():
        assert sum(c['docs'].values())==c['n']=={'train':128,'dev':50}[split]
        assert 0<=c['questions_with_shared_title']<=min(c['questions_with_repeated_title'],c['shared_title_groups'])<=c['n']
t=x['wiki_R0_s1']
a=t['edits']
q=x['wiki_first_R0_RD']
assert q['initial_weights_match'] and q['teacher_calls_and_logps_identical'] and not q['same_after_update']
m=q['counts']
assert m['affected_questions']<=m['affected_episodes']<=m['changed']<=m['cascades']<=m['posts']
assert m['sign_switches']<=m['changed'] and m['changed_gt_1em3']<=m['changed']
assert t['checks']['posted']==a['roots']==r['totals']['deletions']
assert sum(t['rd_insertions_by_source'].values())==a['rd_insertions']
assert a['rd_repaired']==r['totals']['with_replacement']
assert a['hard_cascades']-a['rd_cascades']==a['full_rescues']
assert a['hard_descendants']-a['rd_descendants']==a['saved_descendants']
assert a['saved_descendants']>=a['full_rescues']+a['partial_rescues']
assert a['rd_descendants']==r['totals']['discarded_descendants']
assert r['totals']['with_cascade']==a['rd_cascades']
for k,v in r['totals'].items():
    assert sum(c.get(k,0) for c in r['by_root_wave'].values())==v
    assert r['questions'][k]<=r['episodes'][k]<=v
c=b['counts']
assert c['cuts']==r['by_root_wave']['1']['deletions']
assert c['gained_slots']==r['totals']['immediate_new'] and c['lost_slots']==r['totals']['immediate_lost']
assert c['retained_slots']==c['identical_tokens']+c['changed_tokens']==c['original_slots']-c['lost_slots']
assert c['retained_posted_changed_tokens']<=min(c['changed_tokens'],c['retained_posted'])
assert c['retained_posted']-c['retained_posted_changed_tokens']<=c['identical_tokens']
print('Verified first paired update, 6 splits, 512 rollouts, %d edits, %d first-wave deletions'%(
      a['roots'],c['cuts']))
print('Changed prompts | retained reader %.3f%%, retained posted reply %.3f%%'%(
    100*c['changed_tokens']/c['retained_slots'],100*c['retained_posted_changed_tokens']/c['retained_posted']))
