"""CPU-only audit of pre-existing single-agent call flags. Keep separate from new generation."""
import argparse
from pathlib import Path
from collections import Counter
import json


def audit(path):
    result={}
    for folder in sorted(path.glob("checkpoint_*/H300")):
        seen=set()
        flags=Counter()
        for f in sorted(folder.glob("musique*.json")):
            row=json.loads(f.read_bytes())
            if "reference" not in row or "call" not in row:
                continue
            c=row["call"]
            if row["problem"] in seen:
                raise ValueError("duplicate id")
            seen.add(row["problem"])
            flags[(row["reference"],c["cap"],c["thinking"],c["temperature"],
                   "</think>" in c["text"],c["finish"])]+=1
        if seen:
            result[folder.parent.name]={"n":len(seen),
                "cells":[dict(reference=k[0],cap=k[1],thinking=k[2],temperature=k[3],
                              generated_close_marker=k[4],finish=k[5],count=v)
                         for k,v in sorted(flags.items())]}
    if not result:
        raise ValueError("no archived single-agent references")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e1",type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.e1),indent=2))
