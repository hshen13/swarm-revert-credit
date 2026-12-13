import json,sys
sys.stdout.reconfigure(encoding="utf-8",errors="replace")
fn=sys.argv[1]; start=int(sys.argv[2]) if len(sys.argv)>2 else 0
L=open(fn,encoding="utf-8").read().splitlines()
print(len(L),"records")
for l in L[start:]:
    rec=json.loads(l)
    print("==",rec["key"],"|",rec["title"][:70])
    seen=set()
    for r in rec["found"]:
        if "error" in r: print("     ERR",r["error"][:60]); continue
        if r["src"]=="openreview":
            sig=(r["venue"],r["forum"])
            if sig in seen: continue
            seen.add(sig)
            a=r["authors"] or ["?"]
            f=a[0]["fullname"] if isinstance(a[0],dict) else a[0]
            print("     OR sim=%s venue=%s forum=%s n=%d first=%s"%(r["sim"],r["venue"],r["forum"],len(a),f))
        else:
            print("     CR sim=%s venue=%s year=%s doi=%s pp=%s n=%d first=%s"%(r["sim"],r.get("venue"),r.get("year"),r.get("doi"),r.get("pages"),len(r.get("authors",[])),(r.get("authors") or ["?"])[0]))
