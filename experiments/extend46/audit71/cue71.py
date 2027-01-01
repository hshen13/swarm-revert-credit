"""Local recipient-side controls on existing invented A13 fixtures only.

Cross three valid boards with three values in the router's explicit cue.
Use a fixed recipient, call seed and private table. Off-diagonal cells are
deliberate contradictions and must never enter ordinary evaluation totals.
No task partition, model calls, activation or GPU scoring.
"""
from collections import Counter
from dataclasses import replace
from itertools import product
from fractions import Fraction as F
import json,re

import relaycheck71 as rc
from test_fixture import routes

CODE=r'[A-Z][a-z]{5}'
CUE='Your evidence mentions the board value(s): '
MARK='\nYour evidence:\n'
SEPARATOR='\n\n'+CUE


def need(ok,why):
    if not ok:raise ValueError(why)


class CueOnly:
    """Ignore board contents. Use the explicit router cue and local document."""
    def predict(self,request):
        _,mark,tail=request.text.partition(MARK)
        doc,sep,instruction=tail.partition(SEPARATOR)
        need(mark and sep,'missing recipient table or cue')
        value=instruction.split('.',1)[0]
        first,last=routes(doc)
        answer=(first or last).get(value)
        return 'VALUE: '+answer if answer else 'NONE'


class Capture(rc.Scripted):
    """Generate reference histories from visible statements and retain their actual requests."""
    def __init__(self):
        super().__init__()
        self.requests={}

    def predict(self,request):
        need(request.action not in self.requests,'duplicate call')
        self.requests[request.action]=request
        return super().predict(request)


def render(view):
    run=Capture()
    item=rc.as_item(view,'opaque',task_type=rc.api.TaskInput)
    options=dict(triggered_relay=True,score_outcome=False,train_answerer=False,initial_board=())
    rc.api.run_batch(run,[(item,0,options)],16)
    return run.requests


def cross(triplet):
    """Build recipient prompts only, without targets or evaluation keys."""
    need(len(triplet)==3,'complete triplet required')
    boards,values=[],[]
    template=replace(triplet[0],text='')
    need(template.input_ids is None,'stale token IDs')
    for req in triplet:
        need(replace(req,text='')==template,'reader, seed or configuration drift')
        prefix,sep,tail=req.text.partition(MARK)
        problem,marker,board=prefix.partition('\n\nBoard:')
        doc,tag,instruction=tail.partition(SEPARATOR)
        value=instruction.split('.',1)[0]
        need(marker and board and sep and doc and tag and re.fullmatch(CODE,value)
             and CUE+instruction==rc.api.TRIGGER_INSTRUCTION.format(values=value),'unexpected prompt shape')
        need(value in doc and value in board and sep not in tail,'unmatched router cue')
        if boards:need((problem,doc)==fixed,'question or local table changed')
        fixed=(problem,doc)
        boards.append(prefix)
        values.append(value)
    need(len(set(boards))==len(set(values))==3,'nonvarying stimulus')
    grid={}
    for i,j in product(range(3),repeat=2):
        text=boards[i]+MARK+doc+'\n\n'+rc.api.TRIGGER_INSTRUCTION.format(values=values[j])
        grid[i,j]=replace(template,text=text)
        if i==j:need(grid[i,j]==triplet[i],'diagonal changed')
    return grid


def response_grid(policy,grid):
    """No scoring key, sender index, request index or permutation label is sent to the policy."""
    need(set(grid)==set(product(range(3),repeat=2)),'missing prompt')
    return {k:policy.predict(req) for k,req in grid.items()}


def score(outputs,targets):
    """For each channel, average own-target minus mean other-target hits over all nine calls."""
    need(len(set(targets))==len(targets)==3 and all(re.fullmatch(CODE,t) for t in targets),'invalid targets')
    need(set(outputs)==set(product(range(3),repeat=2)),'missing response')
    tally=Counter(cells=9,diagonal=3,conflicts=6)
    for (i,j),text in outputs.items():
        need(type(text) is str,'unrecorded call')
        hits=[int(text=='VALUE: '+t) for t in targets]
        tally['no_target']+=int(not any(hits))
        if i==j:tally['aligned_correct']+=hits[i]
        else:
            tally['board_followed']+=hits[i]
            tally['cue_followed']+=hits[j]
            tally['neither']+=1-hits[i]-hits[j]
        for channel,selector in [('board',i),('cue',j)]:
            tally[channel+'_twice_sum']+=3*hits[selector]-sum(hits)
    return tally


def finish(t):
    need(t['board_followed']+t['cue_followed']+t['neither']==t['conflicts'],'lost conflict')
    return dict(t,**{k+'_contrast':str(F(t[k+'_twice_sum'],2*t['cells'])) for k in ('board','cue')})


def example(kind,p,q,reverse):
    trio=[rc.fixture(kind,p,q,reverse,i) for i in range(3)]
    calls=[render(view) for view,_ in trio]
    roles={}
    for wave,role,field in ((2,'mediator','mid'),(3,'terminal','answer')):
        slots={key[role] for _,key in trio}
        need(len(slots)==1,'changed reader')
        action=f'wave:{wave}:reader:{slots.pop()}'
        roles[role]=cross([r[action] for r in calls]),[key[field] for _,key in trio]
    return roles


def exercise():
    policies={'table_first':rc.FirstRow(),'board_lookup':rc.Scripted(),'cue_lookup':CueOnly()}
    results={}
    for kind in rc.KINDS:
        cells={r:{p:Counter() for p in policies} for r in ('mediator','terminal')}
        for p,q,reverse in product(range(3),range(3),(False,True)):
            for role,(grid,targets) in example(kind,p,q,reverse).items():
                blinded={policy:response_grid(instance,grid) for policy,instance in policies.items()}
                for policy,data in blinded.items():
                    cells[role][policy].update(score(data,targets))
        results[kind]={r:{p:finish(t) for p,t in cell.items()} for r,cell in cells.items()}
    return dict(simulation=True,scope='Recipient prompts only, scripted histories. Off-diagonal cells conflict. '
                'Repeated fixtures, one codebook. No real model predictions, test results or training effects.',
                conditions=results)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('source checks require standard Python')
    print(json.dumps(exercise(),sort_keys=True))
