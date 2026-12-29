"""Synthetic trajectory. All checks run before any GPU lease."""
from board import MEM,advance,deletion,rank,run
from run import generate,reference,replay,items
from run_eval import Visible,first_deal
from clean_io import digest
from swarm.runtime import prompt_ids

def checks():
    a={'key':'Source','value':'green','sentence':'green dye'}
    b={'key':'Source','value':'black','sentence':'black dye'}
    assert rank('dye',[],[a,b],[0,.5],'scale')==[1,0]
    assert rank('dye',[],[a,b],[0,.5],'bm25')==[0,1]
    assert rank('ink',[],[a,b],[0,.5],'scale')==[]
    assert rank('dye',[],[a,b]*5,[0.]*10,'scale')==list(range(8))
    assert rank('',[],[a,b]*5,[],'recent')==list(range(2,10))
    assert rank('green',[],[a,b],[0,.9],'scale')==[0]
    assert advance([0.],[[0,0]])==[.294,0.]
    assert deletion('1, 2',3,'stop')==[0,1] and deletion('NONE',3,'stop')==[]
    for bad in ('1,1','5','0','-1','ANSWER: Kyoto','1.'):
        assert deletion(bad,3,'stop') is None
    assert deletion('1',3,'length') is None

    class Tokenizer:
        def apply_chat_template(self,messages,**options):
            return list((' '.join(m['content'] for m in messages)).encode())
        def decode(self,ids,**options):return bytes(ids).decode()
    class Engine:
        def __init__(self,trained):self.trained=trained
        def reset_cache(self):return True
        def generate(self,rs):
            nonlocal calls
            out=[]
            for r in rs:
                calls+=1
                if r.action.endswith(':answerer'):t='ANSWER: Kyoto'
                elif r.action.endswith(':cleaner'):t='2'
                elif r.action.startswith('wave:1:'):
                    t='VALUE: Mira Chen' if r.action.endswith(':'+str(founder)) else ('VALUE: 1998' if r.action.endswith(':'+str(year)) else 'NONE')
                else:t='VALUE: Kyoto'
                p=list(prompt_ids(Tokenizer(),r.text,r.thinking,system=r.system))
                out.append(dict(action=r.action,seed=r.seed,cap=r.cap,episode=r.episode,problem=r.problem,
                                temperature=.7,adapter=r.adapter and self.trained,finish='stop',thinking=False,
                                prompt_tokens=len(p),completion_tokens=len(t),cached_prompt_tokens=0,
                                text=t,completion_ids=list(t.encode()),prompt_ids=p))
            return out
    item=Visible('musique:toy','Where was the founder of Luma born?',
                 ('History\nMira Chen founded Luma.','News\nLuma opened in 1998.',
                  'Biography\nMira Chen was born in Kyoto.')+tuple(f'Other{i}\nNo fact.' for i in range(13)))
    hands=first_deal(item)
    founder,year=[next(i for i,h in enumerate(hands) if idx in h) for idx in [0,1]]
    for a in ('base','S-s1'):
        calls=0
        obj=generate(Engine(a!='base'),a,0,item,'toy')
        rows=replay(a,0,item,obj,Tokenizer(),[])
        assert rows[0][0]['posted']==3 and rows[0][1]=='Kyoto'
        assert len(rows)==5 and rows[-1][0]['board_drop']>0 and rows[-1][0]['cleaner_calls']>0
        assert sum(r['calls'] for r,p in rows)-64==calls
    print('Synthetic ranking, cleaner, seeded prompt equivalence, branch sharing and replay passed')
if __name__=='__main__':
    checks()
    assert len(items())==300
    print('300 visible inputs, no labels in runtime')
