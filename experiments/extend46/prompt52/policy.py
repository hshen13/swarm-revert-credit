"""Verbatim scripted policy from the verified development fixture."""
import re
CODE = r"[A-Z][a-z]{5}"


def routes(document):
    entries = re.findall(rf"^Depot ({CODE}) uses carrier ({CODE})\.$",document,re.M)
    ends = re.findall(rf"^Carrier ({CODE}) delivers to harbor ({CODE})\.$",document,re.M)
    return dict(entries),dict(ends)


def dispatch(text,person):
    match = re.search(rf"shipment for {person} was assigned to depot ({CODE})",text)
    if not match:
        return None
    date = re.search(r"(\d\d) [A-Z][a-z]+ \d{4}",text)
    assert date
    return int(date[1]),match[1]


class Scripted:
    """Resolve only observable statements. No labels, document set or roles passed to this object."""
    def __init__(self, omit=(), early_stop=False):
        self.omit, self.early_stop = omit, early_stop

    def predict(self,r):
        assert "opaque" not in r.text
        _,w,role,*idx = r.action.split(":")
        person = re.search(rf"shipment for ({CODE})\?",r.text)[1]
        previous,_,evidence = r.text.partition("Your evidence:\n")
        citations = re.findall(r'":?([^"\n]+)"',previous)
        if role == "answerer":
            found = re.findall(rf"delivers to harbor ({CODE})\.",previous)
            if self.early_stop:
                return "NONE"
            return "ANSWER: "+found[-1] if found else "MORE"
        doc = evidence.split("\n\n",1)[0]
        if int(w)==1:
            if int(idx[0]) in self.omit:
                return "NONE"
            info = dispatch(doc,person)
            return "VALUE: "+info[1] if info else "NONE"
        first,last = routes(doc)
        if first:
            records = [dispatch(c,person) for c in citations]
            supported = [x for x in records if x and x[1] in first]
            if supported:
                return "VALUE: "+first[max(supported)[1]]
        if last:
            for citation in citations:
                m = re.search(rf"uses carrier ({CODE})\.",citation)
                if m and m[1] in last:
                    return "VALUE: "+last[m[1]]
        return "NONE"

    def generate(self,requests):
        return [dict(text=self.predict(r),start=0.,end=1.,seed=r.seed,action=r.action,cap=r.cap,
                     finish="stop",thinking=False,temperature=.7) for r in requests]


