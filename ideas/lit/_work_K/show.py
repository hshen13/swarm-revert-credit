import json,sys,glob
sys.stdout.reconfigure(encoding="utf-8",errors="replace")
want=sys.argv[1].split(",")
n=int(sys.argv[2]) if len(sys.argv)>2 else 1200
seen=set()
for fn in glob.glob("*.jsonl"):
    for l in open(fn,encoding="utf-8"):
        r=json.loads(l)
        if r["id"] in want and r["id"] not in seen:
            seen.add(r["id"])
            print("==",r["id"],r["published"],"|",r["authors"][0],"+%d"%(len(r["authors"])-1),"|",r["title"]);
            print("  ",r["summary"][:n]);
            if r.get("comment") or r.get("journal_ref"): print("   [jr]",r.get("journal_ref"),"[cm]",r.get("comment"))
print("NOTFOUND",[w for w in want if w not in seen])
