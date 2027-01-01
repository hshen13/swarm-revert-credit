"""Separate child process. No scoring-key path or answer arguments."""
import sys
from pathlib import Path
import re

from execute import execute
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"relay51"))
from test_fixture import frozen,ROOT,Scripted

class Guard(Scripted):
    def predict(self,r):
        if r.problem in r.text or re.search(r"\b(primary|backup|mediator|terminal|exclusive|misleading|"
                                           r"drop_both|drop_primary|same_title|distinct_titles)\b",r.text,re.I):
            raise ValueError("identifier or routing role reached a prompt")
        return super().predict(r)

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("normal Python required")
    public,out,h=sys.argv[1:]
    print(execute(frozen(ROOT),Guard(),Path(public),Path(out),h))
