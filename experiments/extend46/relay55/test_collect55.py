"""No model. Check per-token scoring order, suffix conditioning, identity and masks."""
from test_synth import frozen,ROOT,Characters
import synth,activation,collect55 as c
import unittest

class Fake:
    def __init__(self,rows,fault=None):
        self.rows=rows
        self.lora=object()
        self.fault=fault
    def reset_cache(self):
        self.t=0
        return self.fault!='reset'
    def generate(self,requests,temperature):
        out=[]
        group=[x for x in self.rows if self.t<len(x['completion_ids'])]
        for q,r in zip(requests,group,strict=True):
            assert q.input_ids==r['prompt_ids']+r['completion_ids'][:self.t]
            target=r['completion_ids'][self.t]
            assert q.logprob_token_ids==(target,) and not q.prompt_score_tokens
            assert q.temperature==temperature==1. and q.cap==1
            # Deliberately emit a token that differs from the prescribed one.
            lp=-.7+.05*int(q.adapter)
            out.append(dict(problem=q.problem,episode=q.episode,action=q.action,seed=q.seed,
                temperature=temperature,adapter=q.adapter,prompt_ids=list(q.input_ids),
                prompt_tokens=len(q.input_ids),cached_prompt_tokens=0,cap=q.cap,
                completion_ids=[target+1],completion_tokens=1,token_logprobs=[{target:lp,target+1:-3.}]))
        if self.fault=='adapter':out[0]['adapter']=not out[0]['adapter']
        if self.fault=='order':out.reverse()
        if self.fault=='ids':out[0]['prompt_ids'].append(0)
        if self.fault=='truncated':out.pop()
        self.t+=1
        return out

class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api=frozen(ROOT)
        cls.rows=synth.build(cls.api,Characters(),[2,1])
        cls.pin=synth.digest(synth.manifest(cls.rows))
        cls.m=c.prepared(cls.rows,cls.pin)
    def test_stream(self):
        transitions={}
        for label in activation.RUNS[2:]:
            q,b=c.stream(Fake(self.rows),self.api.Request,self.rows,self.m,label)
            transitions[label]=q
            assert b['requests']==sum(z['completion_tokens'] for z in self.m)
            assert b['adapted']==sum(z['completion_tokens'] for z in self.m if activation.enabled(label,z))
        for tag in ['hf_on','hf_off']:
            active=tag=='hf_on'
            transitions[tag]=[dict(r,adapter=active,logp=[-.7+.05*int(active)]*r['completion_tokens']) for r in self.m]
        self.assertTrue(activation.audit(self.m,transitions,manifest_sha256=self.pin)['passed'])
    def test_bad(self):
        for reason in ('adapter','order','ids','truncated','reset'):
            with self.subTest(reason=reason),self.assertRaises(ValueError):
                c.stream(Fake(self.rows,reason),self.api.Request,self.rows,self.m,'mix')

if __name__=='__main__':unittest.main()
