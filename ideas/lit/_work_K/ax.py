"""arXiv API helper for the K duplication check.
  python ax.py ids  out.jsonl  id1,id2,...          fetch records by id (batched)
  python ax.py q    out.jsonl  "<search_query>" [max] [from YYYYMMDD] [to YYYYMMDD]
Records are appended to out.jsonl; a short listing is printed.
Generic User-Agent, no personal data in any request."""
import sys, re, json, time, urllib.request, urllib.parse
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import xml.etree.ElementTree as ET

UA = {"User-Agent": "bibcheck/0.1 (reference verification script)"}
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
BASE = "https://export.arxiv.org/api/query?"


def get(url, tries=5):
    err = ""
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            err = str(e)
            time.sleep(6 * (i + 1))
    return "ERR " + err


def parse(txt):
    recs = []
    root = ET.fromstring(txt)
    for e in root.findall("a:entry", NS):
        idurl = e.find("a:id", NS).text
        if "/abs/" not in idurl:
            continue
        full = idurl.split("/abs/")[-1]
        t = e.find("a:title", NS)
        jr = e.find("x:journal_ref", NS)
        cm = e.find("x:comment", NS)
        doi = e.find("x:doi", NS)
        pc = e.find("x:primary_category", NS)
        recs.append({
            "id": re.sub(r"v\d+$", "", full),
            "ver": full,
            "title": " ".join((t.text or "").split()) if t is not None else "",
            "authors": [a.find("a:name", NS).text for a in e.findall("a:author", NS)],
            "published": e.find("a:published", NS).text[:10],
            "updated": e.find("a:updated", NS).text[:10],
            "journal_ref": jr.text if jr is not None else None,
            "comment": " ".join(cm.text.split()) if cm is not None and cm.text else None,
            "doi": doi.text if doi is not None else None,
            "cat": pc.get("term") if pc is not None else None,
            "summary": " ".join((e.find("a:summary", NS).text or "").split()),
        })
    return recs


def show(r, n=0):
    au = r["authors"]
    print("%s | %s | %s%s | %s" % (r["id"], r["published"], au[0] if au else "?", " +%d" % (len(au) - 1) if len(au) > 1 else "", r["title"]))
    if n:
        print("     " + r["summary"][:n])
    if r.get("journal_ref") or r.get("comment"):
        print("     [jr] %s [cm] %s" % (r.get("journal_ref"), (r.get("comment") or "")[:140]))


def main():
    mode, out = sys.argv[1], sys.argv[2]
    f = open(out, "a", encoding="utf-8")
    if mode == "ids":
        ids = [x for x in re.split(r"[,\s]+", sys.argv[3]) if x]
        snip = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        got = set()
        for i in range(0, len(ids), 40):
            chunk = ids[i:i + 40]
            txt = get(BASE + "id_list=" + ",".join(chunk) + "&max_results=100")
            if txt.startswith("ERR"):
                print("FAILED chunk", chunk, txt)
                continue
            for r in parse(txt):
                got.add(r["id"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                show(r, snip)
            time.sleep(3.5)
        miss = [x for x in ids if x not in got]
        print("MISSING:", miss)
    else:
        q = sys.argv[3]
        mx = int(sys.argv[4]) if len(sys.argv) > 4 else 30
        d0 = sys.argv[5] if len(sys.argv) > 5 else "20240101"
        d1 = sys.argv[6] if len(sys.argv) > 6 else "20261127"
        snip = int(sys.argv[7]) if len(sys.argv) > 7 else 0
        sq = "(%s) AND submittedDate:[%s0000 TO %s2359]" % (q, d0, d1)
        url = BASE + "search_query=" + urllib.parse.quote(sq) + "&max_results=%d&sortBy=submittedDate&sortOrder=descending" % mx
        txt = get(url)
        if txt.startswith("ERR"):
            print("FAILED", txt)
            return
        m = re.search(r"<opensearch:totalResults>(\d+)<", txt)
        print("## Q: %s  total=%s" % (q, m.group(1) if m else "?"))
        for r in parse(txt):
            r["query"] = q
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            show(r, snip)
        time.sleep(3.5)
    f.close()


main()
