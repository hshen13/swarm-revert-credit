"""Fixed-time answer control for the seven relay52 A13 interventions.

All items complete three reader stages before exactly one final answer request
per item in a single batch. Empty frontiers consume no calls. This changes the
answer schedule, potentially the trajectory and cost, not the routing rules.
"""
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from itertools import islice
from pathlib import Path
from types import SimpleNamespace


def _relay52():
    # Load the sibling implementation by path without changing sys.path.
    src = Path(__file__).resolve().parents[1] / "relay52" / "branches.py"
    spec = spec_from_file_location("_relay52_branches",src)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


branches = _relay52()
BRANCHES = branches.BRANCHES
PROTOCOL = "fixed_readout_w4"
READOUT = 4


def _prepare(api,item,ordinal,options,width):
    branches.check(options.get("triggered_relay") is True and options.get("score_outcome") is False
                   and not options.get("initial_board") and width==branches.WIDTH,
                   "expected unscored empty-board triggered relay")
    task = item.policy_input()
    hands = task.policy_evidence_indices(width)
    numbered = [api.sentences(task,hand) for hand in hands]
    shares = [api.render_share(task,hand,lines,prime=True)
              for hand,lines in zip(hands,numbered,strict=True)]
    return SimpleNamespace(task=task,hands=hands,numbered=numbered,shares=shares,
                           episode=f"I8:A1:{width}:{item.id}:{ordinal}",ordinal=ordinal,
                           adapted=options["train_answerer"],edit=options.get("edited_wave"),
                           board=[],waves=[])


def _read(api,engine,states,n):
    # One request batch for this reader stage, with stable item/slot order.
    groups,requests = [],[]
    for s in states:
        slots = (list(range(len(s.hands))) if n==1 else
                 api.frontier(s.task.evidence,s.hands,s.board,n))
        if not slots:
            continue
        triggers = {j:api.reader_triggers(s.task.evidence,s.hands[j],s.board,j,n) for j in slots}
        edit = s.edit if n==1 else None
        if edit is not None:
            branches.check(edit["wave"]==1 and edit["board_before"]==s.board
                           and [w["reader"] for w in edit["readers"]]==slots, "unaligned edit")
        else:
            requests.extend(api.reader_request(s.task,s.episode,n,j,s.shares[j],s.board,triggers[j])
                            for j in slots)
        groups.append((s,slots,triggers,edit))
    responses = iter(engine.generate(requests)) if requests else iter(())
    for s,slots,triggers,edit in groups:
        calls = ([w["call"] for w in edit["readers"]] if edit is not None
                 else list(islice(responses,len(slots))))
        writes,posts = api.reader_writes(s.task,n,slots,calls,s.numbered,s.shares,s.board,
                                        False,None,value_only=True,reject_duplicate_value=True)
        for write in writes:
            write["triggers"] = triggers[write["reader"]]
        before = s.board
        s.board = [*before,*posts]
        start = min(c["start"] for c in calls) if edit is None else None
        end = max(c["end"] for c in calls) if edit is None else None
        s.waves.append(dict(wave=n,readers=writes,answerer=None,final_answerer=False,
                            board_before=before,board=s.board.copy(),start=start,engine_end=end,task_end=end))


def _readout(api,engine,states,width):
    requests = []
    for s in states:
        req = api.answer_request(s.task,s.episode,READOUT,s.board,True,api.VALUE_PROMPTS,prime=True)
        requests.append(replace(req,adapter=True,logprobs=None) if s.adapted else req)
    rows = []
    for s,call in zip(states,engine.generate(requests),strict=True):
        answerer = api.compact(call)
        answer = api.check_answer(answerer["text"])
        s.waves.append(dict(wave=READOUT,readers=[],answerer=answerer,final_answerer=True,
                            board_before=s.board.copy(),board=s.board.copy(),start=call["start"],
                            engine_end=call["end"],task_end=answerer["sequence_end"]))
        start = next(w["start"] for w in s.waves if w["start"] is not None)
        rows.append(dict(protocol=PROTOCOL,cell="A1",problem=s.task.id,episode=s.episode,
                         replicate=s.ordinal,width=width,share_count=width,waves=s.waves,
                         answer=answer,em=None,f1=None,parsable=answer is not None,
                         seconds=max(0.,answerer["sequence_end"]-start),
                         engine_seconds=max(0.,call["end"]-start)))
    return rows


def _batch(api,engine,indexed,width):
    states = [_prepare(api,item,ordinal,options,width) for item,ordinal,options in indexed]
    for n in range(1,READOUT):
        _read(api,engine,states,n)
    return _readout(api,engine,states,width)


def _record_idle_stages(row):
    # relay52 computes elapsed time from the first genuinely executed stage.
    # After that audit, make every skipped stage explicit, without a timestamp,
    # an artificial MORE answer, an invented token, or any additional call.
    events = {w["wave"]:w for w in row["waves"]}
    for n in range(2,READOUT):
        if n not in events:
            board = events[n-1]["board"]
            events[n] = dict(wave=n,readers=[],answerer=None,final_answerer=False,
                             board_before=board.copy(),board=board.copy(),start=None,
                             engine_end=None,task_end=None)
    row["waves"] = [events[n] for n in range(1,READOUT+1)]


def run(api,engine,items,pairs,*,ordinal=0,train_answerer=False):
    """Pass the frozen ours_a13_relay module and the usual relay52 arguments.

    Each branch independently generates all scheduled downstream calls. For
    totals use only audit52.calls: waves may include reused proposals. Use a
    fixed-schedule scorer, not relay52's natural stopping validation.
    """
    def batch(engine,indexed,width):
        return _batch(api,engine,indexed,width)

    out = branches.run(SimpleNamespace(run_batch=batch),engine,items,pairs,
                       ordinal=ordinal,train_answerer=train_answerer)
    for rows in out.values():
        for row in rows:
            _record_idle_stages(row)
    return out
