"""Verify sealed seven-way scripted runs on all 864 development assignments, one complete batch at a time."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zlib

from prepare import prepare,HERE
from score import score,KINDS,BRANCHES

def read_bytes(path,h):
    payload=path.read_bytes()
    if sha256(payload).hexdigest()!=h:
        raise ValueError("commitment changed")
    return json.loads(payload)

def grade(out,seal,private,expected):
    schedule=read_bytes(out/"seal.json",seal)
    assert schedule["scope"]=="development-only" and schedule["n"]==864 and schedule["batch_size"]==24
    assert schedule["input_sha256"]==expected["input_sha256"]
    assert set(x.name for x in out.iterdir())=={"seal.json"}|{f"{i:04}.z" for i in range(0,864,24)}
    assert [(x["start"],x["end"]) for x in schedule["index"]]==[(i,i+24) for i in range(0,864,24)]
    for batch in schedule["index"]:
        raw=zlib.decompress((out/f"{batch['start']:04}.z").read_bytes())
        assert sha256(raw).hexdigest()==batch["sha256"]
    # Open score keys only after every prediction commitment is complete.
    keys=read_bytes(private/"keys.json",expected["keys_sha256"])
    assert len(keys)==len({k["id"] for k in keys})==864
    stats=defaultdict(lambda:defaultdict(Counter))
    for batch in schedule["index"]:
        raw=zlib.decompress((out/f"{batch['start']:04}.z").read_bytes())
        assert sha256(raw).hexdigest()==batch["sha256"]
        rows=json.loads(raw)
        counts=score(rows,keys[batch["start"]:batch["end"]])
        for name,group in counts["groups"].items():
            for b,r in group["branches"].items():
                stats[name][b].update(n=r["n"],calls=r["actual_calls"])
                for k in ("em","mediator_correct","terminal_correct","linked_all","unparsed","early_answer_visible",
                          "early_mid_visible","misleading_backup_posted","no_source_post","mask_empty"):
                    stats[name][b][k]+=r["counts"][k]
            for name2 in ("factual_minus_rerun","factual_minus_sham"):
                d=group["paired"][name2]["counts"]
                assert all(d[k]==0 for k in ("parsed_answer_changed","first_board_changed","final_board_changed",
                                      "different_stop_wave","any_matching_request_reply_changed"))
    assert set(stats)=={"all",*KINDS}
    for kind in KINDS:
        n=216 if kind in ("same_title","distinct_titles","misleading") else 108
        for b in BRANCHES:
            x=stats[kind][b]
            assert x["n"]==n and x["early_answer_visible"]==x["early_mid_visible"]==0
            expected_correct=n
            if b=="drop_both":
                expected_correct=0
            if b=="drop_primary" and kind not in ("same_title","distinct_titles"):
                expected_correct=0
            if b=="drop_first_accepted" and kind not in ("same_title","distinct_titles"):
                expected_correct=0 if kind=="exclusive" else n//2
            assert x["em"]==x["linked_all"]==x["mediator_correct"]==x["terminal_correct"]==expected_correct,(kind,b,x)
    return stats

def main():
    if not __debug__:
        raise RuntimeError("normal Python required")
    with TemporaryDirectory(prefix="dev52-") as tmp:
        work=Path(tmp)
        public,private,out=work/"public",work/"private",work/"predictions"
        report=prepare(public,private)
        c=report["commitment"]
        seal=subprocess.check_output([sys.executable,"-B",str(HERE/"scripted.py"),str(public),str(out),
                                      c["input_sha256"]],text=True,cwd=public).strip()
        stats=grade(out,seal,private,c)
        report.update(scope="software only, cyclic development fixtures, scripted rules, zero model calls",
                      seal=seal,counts=stats,source={p.name:sha256(p.read_bytes()).hexdigest()
                          for p in [*HERE.glob("*.py"),*(HERE.parent/"relay51"/k for k in (
                          "fixture.py","length_matched.py","blindcheck.py","test_fixture.py"))]})
        data=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
        dest=HERE/"SMOKE.json"
        if dest.exists():
            assert data==dest.read_bytes(),"unexpected replay change"
        else:
            with dest.open("xb") as f:
                f.write(data)
        print("scripted only",sha256(data).hexdigest(),{b:(x["n"],x["calls"],x["em"]) for b,x in stats["all"].items()})
if __name__=="__main__":
    main()
