"""Versioned copy of answer56/paired.cycle, with exactly one change.
Only the extra probe uses wave 5 for BOTH modes. Native calls stay intact.
Loaded via bound.py with the existing A13 modules on the import path.
"""
from paired import validate,live,static,check,final,digest,render,asdict,RULES,KEYS

def cycle(api,runner,item,plan,protocol):
    validate(plan,protocol)
    ordinal=plan[0]['rollout']
    offsets=[]
    def part(name,fn):
        start=len(runner.groups)
        result=fn()
        groups=runner.groups[start:]
        check(groups,'branch consumed no requests')
        offsets.append(dict(branch=name,start=start,end=len(runner.groups),calls=sum(map(len,groups))))
        return result
    factual=part('factual',lambda:live.factual(api,runner,item,ordinal,protocol))
    repeat=part('repeat',lambda:live.factual(api,runner,item,ordinal,protocol))
    check(factual['episode']==repeat['episode'] and factual['problem']==repeat['problem']==item.id,'unpaired episodes')
    intact=digest(factual)
    def request(board):
        return api.answer_request(item.policy_input(),factual['episode'],5,board,True,
                                  api.VALUE_PROMPTS,prime=True)
    def probe(board,label):
        q=request(board)
        check(not q.adapter,'adapted answerer')
        reply,=part(label,lambda:runner.generate([q]))
        check(reply['input_hash']==digest(render(runner.tokenizer,q)) and not reply['adapter'],'readout identity')
        return dict(request=digest(asdict(q)),input=reply['input_hash'],request_id=reply['request_id'],
                    answer=api.check_answer(reply['text']),cut=reply['finish']=='length')
    fboard=final(factual)
    fprobe=probe(fboard,'read:factual')
    rprobe=probe(final(repeat),'read:repeat')
    records=[]
    proof=[]
    for pos in plan:
        w,j=pos['wave'],pos['reader']
        prefix=f'{w}/{j}/'
        called=[a for h in factual['waves'] if h['wave']==w for a in h['readers'] if a['reader']==j]
        emitted=[c for c in fboard if (c['wave'],c['reader'])==(w,j)]
        check(len(called)<=1 and len(emitted)==int(bool(called and called[0]['posted'])),'post inventory')
        state='posted' if emitted else 'unposted' if called else 'uncalled'
        boards={'factual':fboard,'repeat':final(repeat)}
        probes={'factual':fprobe,'repeat':rprobe}
        original={'factual':factual,'repeat':repeat}
        category='no_root'
        if state=='posted':
            pair=('sham','actual')
            if int(digest([item.id,ordinal,w,j])[:2],16)%2:pair=pair[::-1]
            for k in pair:
                start=len(runner.groups)
                r=part(prefix+k,lambda:live.resume(api,runner,item,factual,w,j,protocol,suppress=k=='actual'))
                check(r['episode']==factual['episode'] and digest(factual)==intact,'source mutated')
                check(all(int(call['action'].split(':')[1])>w for g in runner.groups[start:] for call in g),
                      'prefix was regenerated or charged twice')
                boards[k]=final(r)
                original[k]=r
            for k in pair:probes[k]=probe(boards[k],prefix+'read:'+k)
            edits=static.edits(api,item,factual,w,j)
            check(set(edits)==set(RULES) and digest(factual)==intact,'incomplete static boards')
            category=static.structure(factual,w,j,edits)
            check(category in ('exclusive','shared','timely','late','self_only','other'),'invalid structure')
            # Collapse identical static requests only. Preserve sham and repeat noise.
            unique={fprobe['request']:fprobe}
            for k in RULES:
                boards[k]=edits[k]
                key=digest(asdict(request(boards[k])))
                if key not in unique:unique[key]=probe(boards[k],prefix+'read:'+k)
                probes[k]=unique[key]
                check(probes[k]['request']==key,'unequal static request')
        records.append(dict(**{k:pos[k] for k in KEYS},protocol=protocol,status=state,structure=category,
                            boards=boards,answers={b:x['answer'] for b,x in probes.items()}))
        proof.append(dict(probes=probes,native={k:dict(sha256=digest(v),answer=v['answer'],
                     wave=v['waves'][-1]['wave'],cut=v['waves'][-1]['answerer']['finish']=='length')
                     for k,v in original.items()}))
    return records,dict(offsets=offsets,rows=proof)
