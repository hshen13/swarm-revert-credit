"""Verify group and distinct-question denominators in a local aggregate release."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"audit53"))
from report import read,h,D,E
def main(ds,seed):
    assert __debug__ and ds in ("wiki","musique","hotpot") and 1<=seed<=5
    ext=f"{ds}-s{seed}.json"
    report=read(D/("report-"+ext))
    cov=read(E/"audit53"/("coverage-"+ext))
    assert h(D/"coverage.py")==cov["script"]
    assert cov["availability"]==report["availability"]==h(E/"audit53"/("availability-"+ext))
    n=cov["training_questions"]
    assert n==128
    for k,g in cov["all_arms"].items():
        hist=g["by_number_of_arms"]
        assert sum(hist.values())==n and n-hist.get("0",0)==g["distinct"]
        rows=[(v[k],report["arms"][a.rsplit("-s",1)[0]]) for a,v in cov["heads"].items()]
        assert len(rows)==4
        assert sum(x["questions"] for x,_ in rows)==sum(int(i)*c for i,c in hist.items())
        assert all(0<=x["questions"]<=x["episodes"]<=min(512,a["availability"].get(k,0))
                   for x,a in rows)
        print(k,g["distinct"],[x["questions"] for x,_ in rows])
    for name,d in report["arms"].items():
        a=d["availability"]
        t=d["timing"]
        b=d["budget"]
        assert a["hard_lost"]==a.get("no_insert",0)+a.get("descendants_with_insertion",0)
        assert sum(v for k,v in t.items() if k.startswith("delay_"))==t.get("too_late",0)
        assert b["policy_calls"]==b["answerer_calls"]+b["reader_calls"]
        assert b["policy_input"]>=b["policy_cached_input"] and b["teacher_input"]>=0
        # Exactly one final reply per trajectory. Other answerer calls are intermediate.
        assert b["policy_trajectories"]==512 and 0<=b["final_cut"]<=512<=b["answerer_calls"]
        print(name,"all calls / final replies, %",round(100*b["policy_cuts"]/b["policy_calls"],4),
              round(100*b["final_cut"]/b["policy_trajectories"],4))
if __name__=="__main__":
    if not __debug__:raise RuntimeError("use normal Python")
    main(sys.argv[1],int(sys.argv[2]))
