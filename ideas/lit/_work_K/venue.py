"""Venue check: for each title, query OpenReview search and Crossref; print matching records.
  python venue.py out.jsonl < titles.txt        (one 'key<TAB>title' per line)
Uses the helper functions in D:/autoresearchpaper/tools/bibcheck/bibcheck_lib.py."""
import sys, re, json, time, urllib.parse, importlib.util
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
spec = importlib.util.spec_from_file_location("b1", "D:/autoresearchpaper/tools/bibcheck/bibcheck_lib.py")
b1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b1)
get, detex, norm, sim, crossref = b1.get, b1.detex, b1.norm, b1.sim, b1.crossref


def openreview(title):
    out = []
    q = urllib.parse.quote(re.sub(r"[^A-Za-z0-9 ]+", " ", detex(title)))
    for base in ("https://api2.openreview.net", "https://api.openreview.net"):
        txt = get(base + "/notes/search?term=%s&type=terms&content=all&source=forum&limit=15" % q, tries=2)
        try:
            notes = json.loads(txt).get("notes", [])
        except Exception:
            out.append({"error": "openreview " + txt[:80]}); continue
        for n in notes:
            c = n.get("content", {})
            v = lambda x: (x.get("value") if isinstance(x, dict) else x)
            t = v(c.get("title", "")) or ""
            s = sim(norm(title), norm(t))
            if s < 0.9: continue
            out.append({"src": "openreview", "sim": round(s, 3), "title": t,
                        "venue": v(c.get("venue", "")) or v(c.get("venueid", "")),
                        "venueid": v(c.get("venueid", "")),
                        "authors": v(c.get("authors", [])) or [], "forum": n.get("forum"),
                        "bibtex": (v(c.get("_bibtex", "")) or "")[:600]})
        time.sleep(1.0)
    return out


f = open(sys.argv[1], "a", encoding="utf-8")
mode = sys.argv[2] if len(sys.argv) > 2 else "both"
for line in sys.stdin.read().splitlines():
    if not line.strip(): continue
    key, title = line.split("\t", 1)
    rec = {"key": key, "title": title, "found": []}
    if mode in ("both", "or"):
        rec["found"] += openreview(title)
    if mode in ("both", "cr"):
        rec["found"] += crossref(title=title); time.sleep(0.6)
    f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
    print("==", key, "|", title)
    seen = set()
    for r in rec["found"]:
        if "error" in r:
            print("     ERR", r["error"]); continue
        if r["src"] == "openreview":
            sig = (r["venue"], r["forum"])
            if sig in seen: continue
            seen.add(sig)
            print("     OR  sim=%s venue=%s forum=%s n_auth=%d first=%s" % (r["sim"], r["venue"], r["forum"], len(r["authors"]), (r["authors"] or ["?"])[0]))
        else:
            print("     CR  sim=%s venue=%s year=%s doi=%s pages=%s n_auth=%d first=%s" % (r["sim"], r.get("venue"), r.get("year"), r.get("doi"), r.get("pages"), len(r.get("authors", [])), (r.get("authors") or ["?"])[0]))
