"""Input consists only of declared task views, source slots and verified factual projections.
This module has no branch rollout or label loader.
"""
from project import check,read,save,inventory,METHODS,BRANCHES,SCHEDULES

def board_only(row,item,pair,ns,v):
    check(set(row)=={'waves','problem','pair'} and row['problem']==item.id and row['pair']==pair,'wrong projection')
    check(len(pair)==2 and pair[0]!=pair[1] and all(type(s)is int and 0<=s<16 for s in pair),'pair')
    t=item.policy_input()
    check(not t.supporting and not getattr(t,'answers',None) and len(t.evidence)==16 and t.id==item.id,
          'expected visible task only')
    q=dict(id=t.id,question=t.question,evidence=list(t.evidence))
    hands=t.policy_evidence_indices(16)
    check(list(map(list,hands))==list(map(list,v.hands_for(q))),'reader assignment')
    numbered=[ns['sentences'](t,h) for h in hands]
    writes={}
    board=[]
    check(2<=len(row['waves'])<=5,'wrong factual length')
    for n,w in enumerate(row['waves'],1):
        check(set(w)=={'wave','board','readers'} and w['wave']==n,'wave schema')
        order=[x['reader'] for x in w['readers']]
        check(order==sorted(set(order)) and (n>1 or order==list(range(16))),'reader list')
        additions=[]
        for x in w['readers']:
            check(set(x)=={'reader','share','call','triggers','posted','check'} and set(x['call'])=={'text'},
                  'proposal schema')
            s=x['reader']
            check(type(s)is int and 0<=s<16 and s==x['share'] and type(x['call']['text'])is str,'slot')
            check(x['triggers']==([] if n==1 else v.triggers(board,n,s,hands[s],q['evidence']))
                  and (n==1 or x['triggers']),'trigger mismatch')
            status,c=v.card(x['call']['text'],s,hands[s],q['evidence'],board,additions)
            check(status==x['check'] and x['posted'] is (status=='posted'),'proposal decision')
            if x['posted']:additions.append(dict(c,wave=n,share=s))
            writes[n,s]=x
        board.extend(additions)
        check(w['board']==board,'board differs')
    first=[x['reader'] for x in board if x['wave']==1 and x['reader'] in pair]
    roots={x['reader']:i for i,x in enumerate(board) if x['wave']==1}
    links={k:x['triggers'] for k,x in writes.items()}
    edits={}
    for tag,mask in zip(BRANCHES,[[pair[0]],[pair[1]],first[:1]],strict=True):
        idx=roots.get(mask[0]) if mask else None
        if idx is None:
            variants=dict.fromkeys(METHODS,board)
        else:
            direct=board[:idx]+board[idx+1:]
            cut,_=ns['cone'](board,writes,idx)
            hard,_=v.edit(board,links,idx,True)
            check(hard==[x for j,x in enumerate(board) if j not in cut],'hard cascade mismatch')
            def retained(y):
                if y['wave']!=2:return True
                return any(x['wave']==1 and x['reader']!=y['reader'] and x['value'] in links[2,y['reader']]
                           for x in direct)
            shallow=[y for y in direct if retained(y)]
            check(shallow==[x for x in direct if x in hard or x['wave']>2],'shallow cascade differs')
            variants={'card':direct,'one':shallow,'hard':hard}
            for name,recursive in [('R0',False),('RD',True)]:
                a,rec=ns['reconstruct'](t,numbered,row,idx,recursive)
                check((a,rec)==v.replay46(row,q,idx,recursive),'readmission verification differs')
                variants[name]=a
        views={k:[[x['wave'],x['reader'],x['value']] for x in b if x['wave'] in (2,3)] for k,b in variants.items()}
        edits[tag]=dict(mask=mask,present=(idx is not None),predictions=views)
    return dict(id=t.id,edits=edits)

def run(ns,v,items,pairs,folder,seal,source,view_pin,batch,out):
    check(len(items)==len(pairs) and len(set(x.id for x in items))==len(items),'coverage')
    meta=inventory(folder,seal,source,view_pin,len(items),batch)
    check(folder.resolve()!=out.resolve() and not out.resolve().is_relative_to(folder.resolve()),'separate output')
    out.mkdir()
    parts=[]
    for k,(name,h) in enumerate(meta['parts']):
        factual=read(folder/name,h)
        start=(k//len(SCHEDULES))*batch
        check(len(factual)==batch,'batch count')
        preds=[board_only(x,items[j],pairs[j],ns,v) for j,x in enumerate(factual,start)]
        parts.append([name,save(out/name,preds)])
    check(meta==inventory(folder,seal,source,view_pin,len(items),batch),'source changed')
    return save(out/'seal.json',dict(n=len(items),batch=batch,run=seal,views=view_pin,parts=parts))
