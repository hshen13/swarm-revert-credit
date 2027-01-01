"""CPU cross-check. Verify the local manifest first for immutable evidence."""
from collections import Counter
from hashlib import sha256
from math import fsum,isclose,isfinite
import json,sys
import check as c
from check import need

def read(f):
    return json.loads(c._raw(f),object_pairs_hook=c._unique)

def h(f):
    return sha256(c._raw(f)).hexdigest()

def compare(rows):
    need(len(rows)>1,'empty sum')
    total,*parts=rows
    need(all(z.keys()==total.keys() for z in parts),'different keys')
    for k,v in total.items():
        if isinstance(v,dict):
            compare([z[k] for z in rows])
        elif k in ('affected_questions','affected_rollouts'):
            need(max(z[k] for z in parts)<=v<=sum(z[k] for z in parts),'subset count')
        elif k in ('sum_abs','sum_signed'):
            need(isfinite(v) and isclose(v,fsum(z[k] for z in parts),abs_tol=1e-12),'contrast sum')
        else:
            need(c._natural(v) and v==sum(z[k] for z in parts),'count sum')

def validate(head,data):
    docs,pins=c._load(head)
    signal=read(c.E/f'audit62/signal-musique-{head}.json')
    need(signal['script']==h(c.ROOT/'audit62/credit_signal.py') and
         all(h(c.ROOT/k)==v for k,v in signal['dependencies'].items()),'code changed')
    need(signal['head']==head and signal['dataset']=='musique' and signal['runtime']==c.RUNTIME
         and signal['training_only'] is True and signal['updates']==len(signal['steps'])==8
         and signal['questions']==128 and signal['rollouts']==512,'bad provenance')
    need(signal['receipt']==pins['receipt'] and signal['decomp']==pins['decomposition']
         and signal['rescue']==pins['rescue'] and signal['report']==docs['receipt']['report'],'bad receipt')
    parts=signal['partition']
    need(parts==['no_cascade','cascade_no_rescue','partial_rescue','full_rescue'],'bad partition')
    sums=Counter()
    for j,step in enumerate(signal['steps'],1):
        x=docs[str(j)]
        need(step['step']==j and step['shadow']==pins[str(j)] and step['summary']==x['source']
             and step['union_sha256']==x['union_sha256'],'bad step')
        u=c._counts(step['strata'])
        need(set(u)<=set(parts) and sum(u.values())==x['counts']['roots']
             and sum(u[k] for k in parts[1:])==x['counts']['hard_cascades']
             and u['partial_rescue']+u['full_rescue']==x['counts']['roots_with_rescue'],'step strata')
        sums.update(u)
    groups=signal['strata']
    need(set(groups)==set(parts)|{'all','cascade','any_rescue','deep','indirect_rescue'},'strata')
    for k,v in groups.items():
        z,q,x=c._counts(v['counts']),c._counts(v['questions']),v['contrasts']
        need(set(z)==set(q) and all((n>0)==(q[t]>0) and q[t]<=min(128,n) for t,n in z.items()),'questions')
        n=z['roots']
        if k in parts:need(n==sums[k],'step count')
        need(z['rd_equals_r0']==n-z['RD_vs_R0_changed'] and z['interaction_changed']==
             z['interaction_negative']+z['interaction_positive'] and z['saved_original_descendants']==
             z['saved_direct']+z['saved_indirect']<=z['hard_lost'],'identities')
        need(z['observed_nonzero']==z[{'R0':'r0','RD':'rd','S':'hard','F-CS':'card'}[head.split('-s')[0]]+'_nonzero'],'arm')
        for label,val in x.items():
            a=val['affected_questions']
            need(a==q[label+'_changed']<=val['affected_rollouts']<=min(512,val['changed'])
                 and val['gt_1em3']==z[label+'_gt_1em3']<=val['changed']==z[label+'_changed']<=n
                 and abs(val['sum_signed'])<=val['sum_abs']+1e-12,'contrast')
        need(isclose(x['interaction']['sum_signed'],x['RD_vs_R0']['sum_signed']-x['S_vs_FCS']['sum_signed'],abs_tol=1e-12),'interaction')
    for i,k in enumerate(('all','cascade','any_rescue')):
        for name in ('counts','contrasts'):
            compare([groups[z][name] for z in [k]+parts[i:]])
    m=groups['all']['counts']
    a=data['static_credit']
    r=data['structural']
    for k in ('roots','hard_lost','saved_direct','saved_indirect','saved_original_descendants','deep'):
        need(m[k]==r[k],'structural totals')
    need(m['readmission_gate_change']==a['any_gate_change'] and m['interaction_positive']==a['positive']
         and m['interaction_negative']==a['negative'] and m['rd_board_equals_r0']==m['roots']-a['repaired_cascades']
         and groups['full_rescue']['counts']['roots']==r['fully_restored_roots']
         and groups['any_rescue']['counts']['interaction_changed']==a['saved'],'linked credit')
    f=groups['full_rescue']['counts']
    need(f['roots']==f['rd_board_equals_r0']==f['rd_equals_r0'] and f['hard_lost']==f['saved_original_descendants'],'full')
    for name,val in data['effects'].items():
        other=groups['all']['contrasts'][name]
        for key,v in val.items():
            need(isclose(other[key],v,abs_tol=1e-12) if key in ('sum_abs','sum_signed') else other[key]==v,'shadow sum')
    return groups

def overlap(seed,arms,report,runs):
    doc=read(c.E/f'audit62/overlap-musique-{len(arms)}-s{seed}.json')
    heads=[f'{a}-s{seed}' for a in arms]
    need(doc['script']==h(c.ROOT/'audit62/overlap.py') and doc['runtime']==c.RUNTIME
         and doc['heads']==heads and set(doc['runs'])==set(heads)
         and doc['first_union']==report['first_update'][seed]['union_sha256'],'overlap binding')
    keys={'hard':('cascade','roots'),'deep':('deep','roots'),'restored':('any_rescue','roots'),
          'indirect':('indirect_rescue','roots'),'restored_changed':('any_rescue','interaction_changed'),
          'deep_changed':('deep','interaction_changed'),'interaction':('all','interaction_changed'),
          'recursive':('all','RD_vs_R0_changed')}
    need(set(keys)==set(doc['questions']),'overlap keys')
    for k,(group,event) in keys.items():
        cells=c._counts(doc['questions'][k])
        need(sum(cells.values())==128 and all(len(t)==len(arms) and set(t)<=set('01') and n>0
             for t,n in cells.items()),'overlap population')
        first=set()
        for j,head in enumerate(heads):
            entry=doc['runs'][head]
            need(entry['signal']==h(c.E/f'audit62/signal-musique-{head}.json') and
                 entry['receipt']==report['runs'][head]['pins']['receipt'],'run binding')
            v=runs[head][group]
            n=sum(z for t,z in cells.items() if t[j]=='1')
            totals=c._counts(entry['counts'][k])
            need(n==v['questions'][event] and totals['roots']==v['counts'][event] and
                 max(totals['first'],totals['gates_off'])<=totals['roots'],'marginal')
            if event=='roots':need(totals['gates_off']==v['counts']['all_gates_off'],'eligibility')
            else:need(totals['gates_off']==0,'changed with gates off')
            first.add(totals['first'])
        need(len(first)==1,'different common batch')
        print(k,'unique',128-cells['0'*len(arms)],'common',cells['1'*len(arms)],'first roots',first.pop())

def main(heads):
    report=c.check(heads)
    runs={}
    for head,data in report['runs'].items():
        groups=validate(head,data)
        runs[head]=groups
        print(head,'roots, lost, saved, S-FCS, RD-R0, interaction, affected questions, all gates off')
        for k in ('all','cascade','deep','partial_rescue','full_rescue','indirect_rescue'):
            v=groups[k]
            print(k,*[v['counts'][j] for j in ('roots','hard_lost','saved_original_descendants',
                'S_vs_FCS_changed','RD_vs_R0_changed','interaction_changed')],
                v['questions']['interaction_changed'],v['counts']['all_gates_off'])
    if {'R0-s1','RD-s1'}<=set(heads):
        cost=read(c.E/'audit62/cost-musique-2-s1.json')
        need(cost['script']==h(c.ROOT/'audit62/run_cost.py') and cost['runtime']==c.RUNTIME
             and set(cost['runs'])=={'R0-s1','RD-s1'},'cost files')
        for head,row in cost['runs'].items():
            a=report['runs'][head]
            z=row['totals']
            need(a['pins']['receipt']==row['receipt'] and row['first_union']==report['first_update']['1']['union_sha256']
                 and z['optimizer_steps']==64 and z['policy_trajectories']==512 and z['steps']==8
                 and z['posts']==a['structural']['roots'] and z['alias_sequences']==a['teacher_sequences']
                 and z['zero_gradient_steps']==len(row['zero_steps']),'cost reconciliation')
            need(z['no_action_steps']==sum(not b['actions'] for b in row['zero_steps'])
                 and z['saved_descendants']==a['structural']['saved_original_descendants']
                 and z['lost_descendants']+z['saved_descendants']==a['structural']['hard_lost']
                 and z['rd_cascades']==a['static_credit']['repaired_cascades']
                 and z['reader_calls']+z['answerer_calls']==z['policy_calls'],'cost mechanism')
            print(head,'zero gradients',z['zero_gradient_steps'],'no action',z['no_action_steps'])
        overlap('1',['R0','RD'],report,runs)
    for seed,v in report['first_update'].items():
        if v['complete_four_arms']:
            overlap(seed,['F-CS','S','R0','RD'],report,runs)
if __name__=='__main__':main(sys.argv[1:])
