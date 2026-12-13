"""Post-hoc class-level law, frozen before E5-E7 results: slopes fitted on S8 cells of E1-E4 only (own class share),
then predicted S8 changes for E5, E6, E7. Writes amend/A21_CLASS_LAW_PREDICTIONS.json."""
import json, math, os, sys
sys.argv = ["x"]
exec(open("/workspace/arr_swarm/amend/claude_class_shares.py").read().split("table = []")[0])
fitE = ["E1", "E2", "E3", "E4"]; out = {"slopes": {}, "predictions": {}, "note": "post-hoc class-level law; own-class share only; S8 cells of E1-E4 used for slopes"}
for name, (a, b) in CON.items():
    pts = []
    for e in fitE:
        f = f"{B}/{e}_S8.json"
        if not os.path.exists(f): continue
        s = shares(W[e]); x = 8 * (s.get(a, 0) - s.get(b, 0)); y = json.load(open(f))["contrasts"][name]["mean"]; pts.append((x, y))
    out["slopes"][name] = sum(x * y for x, y in pts) / sum(x * x for x, _ in pts)
for e in ("E5", "E6", "E7"):
    s = shares(W[e]); out["predictions"][e + "_S8"] = {}
    for name, (a, b) in CON.items():
        x = 8 * (s.get(a, 0) - s.get(b, 0))
        out["predictions"][e + "_S8"][name] = {"S_times_share": x, "predicted": out["slopes"][name] * x,
                                               "existing_result": os.path.exists(f"{B}/{e}_S8.json")}
json.dump(out, open("/workspace/arr_swarm/amend/A21_CLASS_LAW_PREDICTIONS.json", "w"), indent=1)
print(json.dumps(out, indent=1, ensure_ascii=False))
