"""Single-item A13 draw 0. No gold scoring, goal conditioning or seed offsets.

Use factual again with the same ordinal for a repeat. Pass its unmodified
row to resume; suppress=False is a sham. Only the genuine post-edit suffix
goes to the supplied engine. For cost accounting use its Grouped archive,
not the entire row, which deliberately contains the historical prefix.
"""
from copy import deepcopy
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
from types import SimpleNamespace


def _load():
    path = Path(__file__).resolve().parents[1]/"relay53"/"fixed.py"
    spec = spec_from_file_location("_answer56_fixed",path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_fixed = _load()
WIDTH = 16
check = _fixed.branches.check


def _visible(engine,item,ordinal,protocol):
    check(protocol in ("natural","fixed"),"unknown answer schedule")
    check(type(ordinal) is int and ordinal>=0,"invalid ordinal")
    check(getattr(engine,"mode","reader") in ("base","reader"),"answerer must remain frozen")
    task = item.policy_input()
    check(task.task=="T1" and task.id==item.id and type(task.id) is str and task.id
          and ":" not in task.id and not any(s.isspace() for s in task.id),"invalid visible QA item")
    for obj in (item,task):
        check(not any(getattr(obj,k,None) for k in ("answers","answer","reference","supporting")),
              "expected unlabelled item without support metadata")
    # Bind one visible TaskInput for both validation and generation. Preserve
    # the native evidence deal, including zero or several documents per slot.
    return SimpleNamespace(id=task.id,policy_input=lambda:task)


def _run(api,engine,item,ordinal,protocol):
    indexed = [(item,ordinal,dict(train_answerer=False,triggered_relay=True,
                                 initial_board=(),score_outcome=False))]
    if protocol=="natural":
        row, = api.run_batch(engine,indexed,WIDTH)
    else:
        row, = _fixed._batch(api,engine,indexed,WIDTH)
        _fixed._record_idle_stages(row)
    check(row["em"] is row["f1"] is None and row["replicate"]==ordinal
          and row["problem"]==item.id and row["episode"]==f"I8:A1:16:{item.id}:{ordinal}",
          "unexpected A13 result")
    return row


def factual(api,engine,item,ordinal,protocol):
    """Generate one complete reader-only A13 trajectory, with a frozen answerer."""
    return _run(api,engine,_visible(engine,item,ordinal,protocol),ordinal,protocol)


def _groups(waves):
    for w in waves:
        # A natural MORE is decided *before* same-wave reader proposals.
        if w["answerer"] is not None:
            yield [w["answerer"]]
        if w["readers"]:
            yield [r["call"] for r in w["readers"]]


class _History:
    """Serve recorded groups on CPU, then forward later groups unmodified."""
    def __init__(self,row,cut,engine=None,mask=None):
        self.row,self.cut,self.engine,self.mask = row,cut,engine,mask
        self.past = list(_groups(row["waves"][:cut]))
        self.index = 0
        self.actual = []

    def generate(self,requests):
        actions = [r.action for r in requests]
        waves = {int(a.split(":")[1]) for a in actions}
        check(len(waves)==1 and all(q.problem==self.row["problem"] and q.episode==self.row["episode"]
              and q.adapter is (":reader:" in q.action) for q in requests),"invalid group or adapter policy")
        wave, = waves
        if wave>self.cut:
            check(self.index==len(self.past) and self.engine is not None,"missing historical group")
            self.actual.append(actions)
            replies = list(self.engine.generate(requests))
            check(len(replies)==len(requests),"incomplete continuation")
            return replies
        check(self.index<len(self.past) and not self.actual,"unexpected historical group")
        calls = self.past[self.index]
        self.index += 1
        check(actions==[c["action"] for c in calls],"history routing mismatch")
        out = []
        for q,c in zip(requests,calls,strict=True):
            check(c["seed"]==q.seed and c["cap"]==q.cap and not c.get("suppressed",False),
                  "changed action seed, token cap or previously edited history")
            if q.action==self.mask:
                # Temporary times are required by compact() and never
                # exported for the forced action. No artificial token counts.
                out.append(dict(action=q.action,text="NONE",start=c["start"],end=c["start"]))
            else:
                out.append(deepcopy(c))
        return out

    def finish(self,row):
        check(self.index==len(self.past),"unconsumed historical calls")
        expected = [[c["action"] for c in g] for g in _groups(row["waves"][self.cut:])]
        check(self.actual==expected,"missing or additional post-edit generation")
        if self.engine is not None:
            check(bool(self.actual) and self.actual[-1]==[row["waves"][-1]["answerer"]["action"]],
                  "fresh terminal answer missing")


def _validate(api,item,original,ordinal,protocol):
    # Replay all original proposals and stop decisions on CPU before using
    # any live calls. The external Grouped replay binds prompts and token IDs.
    check(original["em"] is original["f1"] is None and original["problem"]==item.id
          and original["width"]==original["share_count"]==WIDTH and original["cell"]=="A1",
          "unexpected source trajectory")
    check(original.get("protocol")==(_fixed.PROTOCOL if protocol=="fixed" else None),
          "source schedule changed")
    tape = _History(original,len(original["waves"]))
    replayed = _run(api,tape,item,ordinal,protocol)
    tape.finish(replayed)
    check(all(replayed[k]==original[k] for k in ("waves","answer","parsable","episode")),
          "factual adjudication or answer changed")


def resume(api,engine,item,original,wave,slot,protocol,*,suppress):
    """Reuse all prior actions and the target wave; regenerate only later waves.

    The target must be a genuinely admitted proposal. A forced NONE participates
    in ordinary readmission checks, allowing a formerly rejected substitute.
    """
    ordinal = original["replicate"]
    visible = _visible(engine,item,ordinal,protocol)
    check(type(suppress) is bool and type(wave) is int and 1<=wave<len(original["waves"])
          and type(slot) is int and 0<=slot<WIDTH,"invalid intervention")
    old = original["waves"][wave-1]
    check(old["wave"]==wave and sum(w["reader"]==slot and w["posted"] for w in old["readers"])==1,
          "target was not an accepted proposal")
    _validate(api,visible,original,ordinal,protocol)
    target = f"wave:{wave}:reader:{slot}"
    history = _History(original,wave,engine,target if suppress else None)
    row = _run(api,history,visible,ordinal,protocol)
    history.finish(row)
    waves = row["waves"]
    check(waves[:wave-1]==original["waves"][:wave-1],"pre-edit history drift")
    edited = waves[wave-1]
    check(edited["board_before"]==old["board_before"] and edited["answerer"]==old["answerer"],
          "prior board or same-wave answerer changed")
    if not suppress:
        check(edited==old,"sham altered history")
    else:
        for current,prior in zip(edited["readers"],old["readers"],strict=True):
            check(current["reader"]==prior["reader"] and current["triggers"]==prior["triggers"],
                  "target-wave participation changed")
            if current["reader"]==slot:
                check(current["check"]=="none" and current["card"] is None and not current["posted"],
                      "forced NONE was not rejected")
                current["call"] = dict(action=target,text="NONE",suppressed=True)
            else:
                check(current["call"]==prior["call"],"non-target proposal changed")
        edited.update(start=None,engine_end=None,task_end=None)
    start = next(w["start"] for w in waves[wave:] if w["start"] is not None)
    row["seconds"] = max(0.,waves[-1]["task_end"]-start)
    row["engine_seconds"] = max(0.,waves[-1]["engine_end"]-start)
    return row
