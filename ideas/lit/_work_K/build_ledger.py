"""Write paper_swarm/BIB_LEDGER.md from ledger_rows.json (made by build_bib.py) plus hand notes."""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "paper_swarm"))
rows = json.load(open(os.path.join(HERE, "ledger_rows.json"), encoding="utf-8"))
NOTES = json.load(open(os.path.join(HERE, "ledger_notes.json"), encoding="utf-8"))

out = []
out.append("# BIB_LEDGER: references.bib for the swarm RL + rubric paper\n")
out.append("Built 2026-11-26 by `lit/_work_K/build_bib.py`. %d entries, all checked against a primary record fetched on that date: 60 chosen for related work and the experimental setup, plus 8 added because `sections/related.tex` already cites them (marked in the Used-for column). Raw records are kept in `lit/_work_K/` (`*.jsonl` from the arXiv API, `venue1.jsonl` to `venue4.jsonl` from the OpenReview API and Crossref, `usenix_*.html`, `neurips_db2021.html`, `crossref_manual.jsonl`).\n" % len(rows))
out.append("Rules applied:\n")
out.append("- Title, authors and year are copied by script from the fetched record. Where a venue record exists (Crossref DOI, OpenReview acceptance record, USENIX page, NeurIPS proceedings page) the entry follows that record and keeps the arXiv id in `eprint` and `note`; otherwise the entry is an arXiv preprint with the v1 year.\n- If the OpenReview author list names the same people as the arXiv record, the arXiv spelling is used (OpenReview profiles sometimes store names in lower case). Any other difference between the venue record and the arXiv record is listed in the Notes column.\n- Venue names for OpenReview-verified entries are written without ordinal numbers or page ranges, because the OpenReview record gives only the venue label.\n- DBLP was not queried. Requests carried a generic User-Agent and no personal or project information.\n- Key: `arx` + arXiv id without the dot; `firstauthorYEARword` for the one entry with no arXiv id.\n")
out.append("## Verified entries\n")
out.append("| Key | Id / DOI | Source checked | Date | Used for | Notes |")
out.append("|---|---|---|---|---|---|")
for r in rows:
    key = r.split("`")[1]
    out.append(r + " " + NOTES.get(key, "") + " |")
out.append("")
out.append("## UNVERIFIED (kept out of references.bib)\n")
out.append("| Item | What was tried | Status |")
out.append("|---|---|---|")
for u in NOTES["_unverified"]:
    out.append("| %s | %s | %s |" % tuple(u))
out.append("")
out.append("## Venue claims that were not confirmed on a venue record\n")
for u in NOTES["_venue_unconfirmed"]:
    out.append("- " + u)
out.append("")
out.append("## Verified through the arXiv API in this session but not placed in the bib\n")
out.append(NOTES["_spare"])
out.append("")
open(os.path.join(OUT, "BIB_LEDGER.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out))
print("ledger rows", len(rows))
