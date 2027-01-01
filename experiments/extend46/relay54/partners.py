"""Slot-selective LoRA using relay53's unmodified schedule and token checks.

Use cycle/run/replay with the execute53 signatures and mode 'sources',
'others', or 'all'. Keep the native engine and the stack in reader mode.
Call.request is the unaltered A13 eligibility request. Call.adapter reports
actual use. Call.submitted_sha256 binds the request sent to the engine.
No answer keys, role hints, or extra model calls are used.
"""
from copy import copy
from dataclasses import asdict,replace
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import sys
from types import MappingProxyType


def _scheduler():
    """Load a private scheduler instance. No edits to shared execute53 globals."""
    folder = Path(__file__).resolve().parents[1]/"relay53"
    spec = spec_from_file_location("_relay54_job",folder/"execute53.py")
    job = module_from_spec(spec)
    previous = sys.path[:]
    try:
        sys.path.insert(0,str(folder))
        spec.loader.exec_module(job)
        import engine53
        import branches
        if job.Grouped is not engine53.Grouped or job.natural is not branches.run:
            raise ImportError("inconsistent scheduler bindings")
        return job,engine53,branches
    finally:
        sys.path[:] = previous


_job,native,branches = _scheduler()
check,digest = native.check,native.digest
MODES = ("sources","others","all")
PROTOCOLS = _job.PROTOCOLS


def enabled(req,pairs,mode):
    check(req.problem in pairs and mode in MODES,"unassigned reader policy")
    if native.role_of(req)=="answerer":
        return False
    slot = int(req.action.rsplit(":",1)[1])
    source = slot in pairs[req.problem]
    return mode=="all" or (source if mode=="sources" else not source)


def fingerprint(q):
    return digest(asdict(q))


class Dispatch:
    """One mixed native submission. Never split, reorder, or edit prompts."""
    def __init__(self,engine,pairs,mode):
        self.engine,self.pairs,self.mode = engine,pairs,mode

    def __getattr__(self,name):
        return getattr(self.engine,name)

    def generate(self,requests,temperature):
        submitted = [replace(q,adapter=enabled(q,self.pairs,self.mode)) for q in requests]
        hashes = [fingerprint(q) for q in submitted]
        calls = list(self.engine.generate(submitted,temperature=temperature))
        check(hashes==[fingerprint(q) for q in submitted],"native requests changed")
        check(len(calls)==len(submitted),"incomplete mixed submission")
        for q,reply in zip(submitted,calls,strict=True):
            check(reply["adapter"] is q.adapter,"native adapter disagrees with submitted request")
        self.last = hashes
        return calls


class PartnerGrouped(native.Grouped):
    """The reader engine stays loaded. Only individual reader requests opt out."""
    def __init__(self,tokenizer,stops,mode,caps,pairs,*,engine=None,saved=None):
        check(mode in MODES,"unknown partner mode")
        self.pairs = MappingProxyType(dict(pairs))
        self.policy = mode
        self.assignment = digest(list(self.pairs.items()))
        self.submitted = []
        self.envelope = saved
        inner = None
        if saved is not None:
            check(isinstance(saved,dict) and saved.get("sha256")==digest({
                k:v for k,v in saved.items() if k!="sha256"}),"damaged partner archive")
            route = saved["partners"]
            check(route["mode"]==mode and route["pairs_sha256"]==self.assignment,
                  "partner selection changed")
            inner = {k:v for k,v in saved.items() if k!="partners"}
            inner["sha256"] = route["grouped_sha256"]
        live = None if engine is None else Dispatch(engine,self.pairs,mode)
        super().__init__(tokenizer,stops,"reader",caps=caps,engine=live,saved=inner)

    def response(self,q,ids,key,role,call,position):
        # Grouped.generate already checked the original Request, batch,
        # loaded adapter and prompt. Validate the observed token stream with
        # Grouped.response itself under that slot's required effective mode.
        # A frozen reader uses the same eligibility request as in base A13.
        active = enabled(q,self.pairs,self.policy)
        check(call["adapter"] is active,"effective adapter disagrees with assigned slot")
        view = copy(self)
        view.mode = "reader" if active or role=="answerer" else "base"
        native.check_request(q,view.mode,self.caps)
        return native.Grouped.response(view,q,ids,key,role,call,position)

    def generate(self,requests):
        batch = list(requests)
        rows = super().generate(batch)
        self.failed = True
        hashes = [fingerprint(replace(q,adapter=enabled(q,self.pairs,self.policy))) for q in batch]
        if self.engine is not None:
            check(hashes==self.engine.last,"submitted request drift")
        else:
            expected = self.envelope["partners"]["submitted_sha256"]
            check(len(self.submitted)<len(expected) and hashes==expected[len(self.submitted)],
                  "submitted request mismatch")
        self.submitted.append(hashes)
        # The native archive is unchanged. Returned rows are deep copies
        # carrying the additional pointer to the actual dispatched request.
        for row,h in zip(rows,hashes,strict=True):
            row["submitted_sha256"] = h
        self.failed = False
        return rows

    def finish(self):
        inner = super().finish()
        check(not inner["stats"]["roles"]["answerer"]["adapted_calls"],"adapted answerer")
        meta = dict(mode=self.policy,pairs_sha256=self.assignment,
                    submitted_sha256=self.submitted,grouped_sha256=inner["sha256"])
        result = dict(inner,partners=meta)
        result["sha256"] = digest({k:v for k,v in result.items() if k!="sha256"})
        if self.envelope is not None:
            check(result==self.envelope,"partner archive changed")
        return result


def cycle(api,items,pairs,protocol,tokenizer,stops,mode,caps,*,engine=None,saved=None):
    check(protocol in PROTOCOLS,"answer schedule")
    items,pairs = list(items),list(pairs)
    slots = branches.scope(items,pairs,0,False)
    runner = PartnerGrouped(tokenizer,stops,mode,caps,slots,engine=engine,saved=saved)
    rows = PROTOCOLS[protocol](api,runner,items,pairs,train_answerer=False)
    archive = runner.finish()
    return rows,archive,_job.account(rows,archive)


# Reuse the exact run and replay code, including the input, stack, file,
# digest and cost checks. Only the private instance's cycle is specialized.
_job.cycle = cycle


def _settings(stack,mode):
    check(mode in MODES,"unknown partner mode")
    check(stack.get("mode")=="reader" or (stack.get("scripted") is True and "mode" not in stack),
          "keep native stack in reader mode")


def run(api,tokenizer,stops,mode,caps,engine,out,*,stack,n=864,batch=24):
    _settings(stack,mode)
    return _job.run(api,tokenizer,stops,mode,caps,engine,out,stack=stack,n=n,batch=batch)


def replay(api,tokenizer,stops,mode,caps,out,seal,*,stack,n=864,batch=24):
    _settings(stack,mode)
    yield from _job.replay(api,tokenizer,stops,mode,caps,out,seal,stack=stack,n=n,batch=batch)
