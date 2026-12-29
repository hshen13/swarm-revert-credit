"""Live, question-local whiteboard interventions. Takes visible inputs, never labels."""
from collections import Counter
from dataclasses import replace
import math
import re

MEM = ('full','recent','bm25','scale','clean')
K = 8

def tokens(text):
    return re.findall(r'[^\W_]+', text.casefold())

def rank(question, triggers, board, weights, mode):
    if mode in ('full','clean'):
        return list(range(len(board)))
    if mode == 'recent':
        return list(range(max(0,len(board)-K),len(board)))
    assert mode in ('bm25','scale')
    if not board:
        return []
    terms = sorted(set(tokens(' '.join([question,*triggers]))))
    docs = [Counter(tokens(' '.join([c['key'],c['value'],c['sentence']]))) for c in board]
    n = len(docs)
    mean_len = sum(sum(d.values()) for d in docs) / n
    if mean_len == 0:
        return []
    freq = {t:sum(t in d for d in docs) for t in terms}
    idf = {t:math.log1p((n-f+.5)/(f+.5)) for t,f in freq.items()}
    def score(d):
        regularizer = 1.5*(.25+.75*sum(d.values())/mean_len)
        return sum(idf[t]*d[t]*2.5/(d[t]+regularizer) for t in terms if t in d)
    rel = list(map(score,docs))
    positive = [i for i,x in enumerate(rel) if x>0]
    if not positive:
        return []
    hi = max(rel)
    return sorted(positive,key=lambda i:(-(rel[i]/hi+(weights[i] if mode=='scale' else 0)),i))[:K]

def advance(weights,refs):
    updated = weights[:]
    for cited in refs:
        for idx in sorted(set(cited)):
            updated[idx] += .3*(1-updated[idx])
        updated.append(0.)
        updated = [v*.98 for v in updated]
    return updated

def deletion(text,n,finish):
    text = text.strip()
    if finish=='length':
        return None
    if text=='NONE':
        return []
    if not re.fullmatch(r'[1-9]\d?(?:\s*,\s*[1-9]\d?)*', text):
        return None
    ids = [int(x)-1 for x in text.split(',')]
    if len(ids)!=len(set(ids)) or max(ids)>=n:
        return None
    return sorted(ids)

def clean_prompt(question,board):
    records = '\n'.join(f'[{i+1}] {c["key"]} | {c["value"]} | {c["sentence"]}' for i,c in enumerate(board))
    return (f'Question: {question}\nWhiteboard:\n{records}\n\n'
            'You are the whiteboard cleaner. Remove messages that are clearly useless for this question or '
            'redundant with a better message. Preserve facts that could lead another reader to the answer. '
            'If unsure, keep the message. Return only the numbers of the messages to REMOVE, separated by '
            'commas, or NONE if all should stay. Do not answer the question.')

def run(item,mode,trained,invoke):
    from swarm.ours_a13_relay import frontier,reader_request,reader_triggers
    from swarm.ours_v4 import VALUE_PROMPTS,answer_request,make_request,reader_writes,render_share,sentences
    from swarm.ours_v3 import check_answer
    from run_eval import first_deal
    assert mode in MEM
    task = item.policy_input()
    assert not task.supporting
    hands = first_deal(item)
    numbered = [sentences(task,h) for h in hands]
    shares = [render_share(task,h,lines,prime=True) for h,lines in zip(hands,numbered,strict=True)]
    episode = 'I8:A1:16:'+item.id+':0'
    board,weights,events = [],[],[]
    counts = dict(cleaner_calls=0,invalid_cleaner=0,board_drop=0,read_changes=0,reads=0,
                  trimmed=0,skipped_cleaner=0,reranked=0,shown_cards=0,hidden_cards=0,posted=0)
    used,answers = 0,0
    def view(values):
        order = rank(task.question,values,board,weights,mode)
        if mode=='scale':
            counts['reranked'] += int(order!=rank(task.question,values,board,weights,'bm25'))
        counts['reads'] += 1
        counts['read_changes'] += int(order!=list(range(len(board))))
        counts['shown_cards'] += len(order)
        counts['hidden_cards'] += len(board)-len(order)
        events.append(['read',wave,order])
        return [board[j] for j in order]
    for wave in range(1,6):
        slots = list(range(16)) if wave==1 else frontier(task.evidence,hands,board,wave)
        final = wave>4 or not slots or used>=64
        if final or wave>=3:
            req = answer_request(task,episode,wave,view([]),final,VALUE_PROMPTS,prime=True)
            [res] = invoke([replace(req,adapter=trained)])
            answers += 1
            if final or res['text'].strip()!='MORE':
                assert used<=64 and answers<=3
                return dict(answer=check_answer(res['text']),visible=board,events=events,**counts)
        counts['trimmed'] += max(0,len(slots)-(64-used))
        slots = slots[:64-used]
        assert slots
        trigger = {i:reader_triggers(task.evidence,hands[i],board,i,wave) for i in slots}
        requests = [reader_request(task,episode,wave,i,shares[i],view(trigger[i]),trigger[i]) for i in slots]
        replies = invoke(requests)
        used += len(slots)
        writes,new = reader_writes(task,wave,slots,replies,numbered,shares,board,False,None,
                                   value_only=True,reject_duplicate_value=True)
        parents = []
        for c in new:
            i = c['reader']
            assert c['paragraph'] in hands[i]
            parents.append([k for k,p in enumerate(board) if p['wave']==wave-1 and p['reader']!=i
                            and p['value'] in trigger[i]])
        events.append(['post',wave,[(w['reader'],w['check']) for w in writes],new,parents])
        weights = advance(weights,parents)
        board.extend(new)
        counts['posted'] += len(new)
        if mode=='clean' and new and len(board)>=2:
            if used>=64:
                counts['skipped_cleaner'] += 1
                continue
            req = make_request(task,episode,wave,'cleaner',clean_prompt(task.question,board),
                               32,VALUE_PROMPTS,adapter=trained)
            [res] = invoke([req])
            used += 1
            counts['cleaner_calls'] += 1
            drop = deletion(res['text'],len(board),res['finish'])
            counts['invalid_cleaner'] += int(drop is None)
            events.append(['drop',wave,drop])
            if drop:
                counts['board_drop'] += len(drop)
                board = [c for i,c in enumerate(board) if i not in drop]
                weights = [v for i,v in enumerate(weights) if i not in drop]
    raise RuntimeError('No final decision')
