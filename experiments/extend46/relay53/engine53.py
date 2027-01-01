"""Blind A13 inference and token-exact grouped replay for relay52.branches.

No datasets, routing metadata, score keys or file writes. Caller controls the
model and adapter checkpoint. Use one Grouped per policy and ordered run.
The archive digest detects damage. Pin the digest independently before scoring.
"""
from copy import deepcopy
from dataclasses import asdict
from hashlib import blake2s, sha256
import json
from math import isfinite
from pathlib import Path
import re


SYSTEM = "Solve the task by following the instructions for your assigned role."
SEED = 20261126
MODES = ("base","reader","both")
MAX_CONTEXT = 40960
TIMING = {"start","end","sequence_start","sequence_end","first_token_time","last_token_time",
          "wall_seconds","gpu_seconds","decode_seconds","batch_wall_seconds","preemptions"}
COUNTS = ("prompt_tokens","cached_prompt_tokens","uncached_prompt_tokens","completion_tokens",
          "total_tokens","uncached_tokens")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(x):
    return sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,
                             separators=(",",":")).encode()).hexdigest()


def native_stops(folder,tokenizer):
    """Read only the native model settings, as in swarm.engine.Engine."""
    root = Path(folder)
    gc = root/"generation_config.json"
    eos = json.loads(gc.read_bytes()).get("eos_token_id") if gc.is_file() else None
    if eos is None:
        cfg = json.loads((root/"config.json").read_bytes())
        eos = cfg.get("text_config",{}).get("eos_token_id",cfg.get("eos_token_id"))
    candidates = (eos if isinstance(eos,list) else [eos])+[tokenizer.eos_token_id]
    out = list(dict.fromkeys(i for i in candidates if i is not None))
    check(out and all(type(i) is int and i>=0 for i in out),"invalid native stops")
    return out


def stable_seed(episode,action):
    payload = json.dumps([SEED,episode,action],separators=(",",":"),ensure_ascii=False).encode()
    return int.from_bytes(blake2s(payload,digest_size=8).digest(),"big") >> 1


def role_of(q):
    match = re.fullmatch(r"wave:([1-5]):(reader:(?:[0-9]|1[0-5])|answerer)",q.action)
    check(match is not None,"invalid A13 action")
    role = match[2].split(":")[0]
    check((role=="reader" and match[1]!="5") or (role=="answerer" and match[1]!="1"),
          "role is invalid in this wave")
    return role


def check_request(q,mode,caps):
    role = role_of(q)
    check(isinstance(q.problem,str) and re.fullmatch(r"[^:\s]+",q.problem) and
          re.fullmatch(r"I8:A1:16:"+re.escape(q.problem)+r":(?:0|[1-9][0-9]*)",q.episode),
          "non-opaque or unexpected episode ID")
    check(q.system==SYSTEM and isinstance(q.text,str) and q.text and
          type(q.seed) is int and q.seed==stable_seed(q.episode,q.action),"request text, system or seed")
    check(q.adapter is (role=="reader" or mode=="both"),"wrong policy eligibility for this role")
    check(type(q.cap) is int and q.cap==caps[role],"cap differs from the frozen worktree")
    check(q.thinking is False and q.temperature in (None,.7) and q.input_ids is None and
          q.stop_text is None and q.min_tokens==0 and q.prompt_score_tokens==0 and
          q.prompt_score_tokenwise is False and q.logprobs is None and q.logprob_token_ids==() and
          q.card_token_limit is None and q.force_first_token is None and
          q.thinking_token_limit is None and q.visible_token_limit is None,"nonstandard decoding or scoring request")
    return role


def render(tok,q):
    ids = list(tok.apply_chat_template([{"role":"system","content":q.system},{"role":"user","content":q.text}],
               tokenize=True,add_generation_prompt=True,return_dict=False,enable_thinking=False))
    check(ids and all(type(i) is int and i>=0 for i in ids) and
          len(ids)+q.cap<=MAX_CONTEXT,"invalid prompt or context overflow")
    return ids


def counter():
    return dict(calls=0,cut=0,adapted_calls=0,**dict.fromkeys(COUNTS,0))


def account(counts,row):
    counts["calls"] += 1
    counts["cut"] += int(row["finish"]=="length")
    counts["adapted_calls"] += int(row["adapter"])
    for k in COUNTS:
        counts[k] += row[k]


def binding(engine):
    loaded = engine.lora
    return (id(loaded),*(getattr(loaded,k,None) for k in ("lora_name","lora_int_id","lora_path")))


class Grouped:
    """Exactly one native generate call per incoming group. No sampling retries.

    mode='base': engine.lora is None and train_answerer=False
    mode='reader': engine.lora is set and train_answerer=False
    mode='both': engine.lora is set and train_answerer=True
    Replay receives saved=archive instead of a live engine. Call finish() to
    require exact exhaustion and to obtain the verified archive.
    """
    def __init__(self,tokenizer,stops,mode="base",*,engine=None,saved=None,caps=(32,16)):
        check((engine is None)!=(saved is None),"choose one of live generation and saved replay")
        check(mode in MODES,"unknown policy mode")
        check(tuple(caps) in ((32,16),(64,32)) and all(type(x) is int for x in caps),"invalid cap pair")
        stops = list(stops)
        check(stops and all(type(i) is int and i>=0 for i in stops) and len(set(stops))==len(stops),
              "empty or invalid stop list")
        eos = getattr(tokenizer,"eos_token_id",None)
        check(eos is None or eos in stops,"tokenizer EOS missing from stops")
        self.engine,self.tokenizer,self.saved = engine,tokenizer,saved
        self.mode,self.stops = mode,stops
        self.caps = dict(zip(("reader","answerer"),caps,strict=True))
        self.header = dict(schema=1,mode=mode,stops=stops,caps=list(caps))
        self.groups = []
        self.stats = dict(**counter(),submissions=[],roles={k:counter() for k in self.caps})
        self.closed = self.failed = False
        if engine is not None:
            check(hasattr(engine,"lora") and ((engine.lora is None)==(mode=="base")),"LoRA load mismatch")
            self.bound = binding(engine)
            self.check_live()
        else:
            check(isinstance(saved,dict) and set(saved)==set(self.header)|{"sha256","groups","stats"},
                  "unexpected archive")
            self.commitment = saved["sha256"]
            check(digest({k:v for k,v in saved.items() if k!="sha256"})==self.commitment,"damaged archive")
            check(all(saved[k]==v for k,v in self.header.items()) and isinstance(saved["groups"],list),
                  "policy, stops or limits changed")

    def check_live(self):
        check(binding(self.engine)==self.bound and list(getattr(self.engine,"stops",self.stops))==self.stops,
              "active adapter or stop list changed")
        check(not getattr(self.engine,"prime_shared_prefixes",False),"unlogged warmup requests")

    def response(self,q,ids,key,role,call,position):
        group = len(self.groups)
        used = role=="reader" and self.mode!="base" or role=="answerer" and self.mode=="both"
        for name in ("problem","episode","action","seed","cap"):
            check(type(call[name]) is type(getattr(q,name)) and call[name]==getattr(q,name),
                  "mismatched response "+name)
        check(call["adapter"] is used and call["thinking"] is False and call["temperature"]==.7,
              "incorrect effective adapter or decoding options")
        p,cache,n = (call[k] for k in ("prompt_tokens","cached_prompt_tokens","completion_tokens"))
        new = call["completion_ids"]
        check(all(type(i) is int for i in (p,cache,n)) and p==len(ids) and 0<=cache<=p,
              "invalid prompt accounting")
        check(isinstance(new,list) and 0<n==len(new)<=q.cap and
              all(type(i) is int and i>=0 for i in new) and not set(new[:-1]).intersection(self.stops),
              "invalid completion or premature stop")
        stopped = new[-1] in self.stops
        check((call["finish"]=="stop" and stopped) or (call["finish"]=="length" and n==q.cap),
              "inconsistent finish reason")
        text = self.tokenizer.decode(new[:-1] if stopped else new,skip_special_tokens=False)
        check(isinstance(text,str) and text==call["text"],"decoded reply differs")
        timing = {k:call[k] for k in sorted(TIMING) if k in call}
        check(all(type(timing.get(k)) in (int,float) for k in ("start","end")) and
              all(v is None or (type(v) in (int,float) and isfinite(v)) for v in timing.values()) and
              timing["start"]<=timing["end"],"invalid timing record")
        rec = dict(problem=q.problem,episode=q.episode,action=q.action,seed=q.seed,cap=q.cap,
                   adapter=used,thinking=False,temperature=.7,prompt_tokens=p,cached_prompt_tokens=cache,
                   uncached_prompt_tokens=p-cache,completion_tokens=n,total_tokens=p+n,uncached_tokens=p-cache+n,
                   text=text,completion_ids=list(new),finish=call["finish"],input_hash=digest(ids),
                   completion_hash=digest(new),request=key,group=group,position=position,
                   request_id=digest([self.mode,group,position,key]),**timing)
        if self.engine is not None:
            check(call["prompt_ids"]==ids,"incorrect rendered prompt")
        else:
            check(digest(rec)==digest(call),"unreproducible saved call")
        return rec

    def generate(self,requests):
        check(not self.closed and not self.failed,"archive already closed or submission failed")
        self.failed = True
        batch = list(requests)
        check(batch,"empty generation group")
        roles = [check_request(q,self.mode,self.caps) for q in batch]
        ids = [render(self.tokenizer,q) for q in batch]
        keys = [digest(asdict(q)) for q in batch]
        check(len({(q.episode,q.action) for q in batch})==len(batch),"duplicate within group")
        if self.engine is not None:
            self.check_live()
            calls = list(self.engine.generate(list(batch),temperature=.7))
            self.check_live()
            check(keys==[digest(asdict(q)) for q in batch],"requests changed in generation")
        else:
            check(len(self.groups)<len(self.saved["groups"]),"archive exhausted early")
            calls = self.saved["groups"][len(self.groups)]
        check(type(calls) is list and len(calls)==len(batch),"missing or extra response")
        rows = [self.response(q,prompt,key,role,call,i)
                for i,(q,prompt,key,role,call) in enumerate(zip(batch,ids,keys,roles,calls,strict=True))]
        for role,row in zip(roles,rows,strict=True):
            account(self.stats,row)
            account(self.stats["roles"][role],row)
        self.stats["submissions"].append(len(rows))
        self.groups.append(rows)
        self.failed = False
        return deepcopy(rows)

    def finish(self):
        check(not self.failed,"incomplete generation")
        if self.engine is not None:
            self.check_live()
        else:
            check(len(self.groups)==len(self.saved["groups"]),"unconsumed archive groups")
        result = dict(**self.header,groups=self.groups,stats=self.stats)
        result["sha256"] = digest(result)
        if self.saved is not None:
            check(result["sha256"]==self.commitment and result==self.saved,"archive or statistics changed")
        self.closed = True
        return result
