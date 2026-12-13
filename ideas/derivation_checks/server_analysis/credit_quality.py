# Read-only, CPU. On the saved smoke_v2 T1 rollouts (16 slots), compare ways of giving credit to a part
# against the credit an oracle would give, I_k * (t_k - mean t_k), where t_k is known from the gold hops.
# t_k = 0 when the part's share holds a hop and its kept card misses it, else 1 (series system over the 4 parts).
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/workspace/arr_swarm/code")
from swarm import ours_v2_metrics as M  # noqa: E402

ROOT = Path("/workspace/arr_swarm")
rng = np.random.default_rng(0)


def sig(x):
    return 1 / (1 + np.exp(-x))


def load(base):
    saved = json.loads((ROOT / f"results/smoke_v2/protocol/{base}/musique/b16/repeat0.json").read_text())
    rows = saved["rows"]
    problems = {p.id: p for p in M.load_problems("musique", "dev")}
    labels = M.qa_gold_labels(rows, problems)
    fit = json.loads((ROOT / f"results/smoke_v2/offline/{base}_T1.json").read_text())["fit"]
    tasks = []
    for row, labs in zip(rows, labels):
        kept = []
        for att, (right, has) in zip(row["attempts"], labs):
            if att["kept"]:
                kept.append((att["position"], list(att["l_j"]), att["s0"], 0.0 if (has and not right) else 1.0, bool(has)))
        kept.sort()
        if len(kept) != 4:
            continue
        tasks.append({"Y": float(row["merge"]["em"]), "l": np.array([k[1] for k in kept]),
                      "s0": np.array([k[2] for k in kept]), "t": np.array([k[3] for k in kept]),
                      "hop": np.array([k[4] for k in kept])})
    return tasks, fit


def credits(tasks, q, m):
    """q: array tasks x 4 of P(part fine | rubric). Returns dict name -> array tasks x 4."""
    Y = np.array([t["Y"] for t in tasks])[:, None]
    T = np.array([t["t"] for t in tasks])
    qbar = q.mean(0, keepdims=True)
    prod_all = q.prod(1, keepdims=True)
    prod_others = prod_all / np.clip(q, 1e-9, None)
    imp = m * np.array([np.prod(np.delete(qbar[0], k)) for k in range(4)])[None, :]
    post0 = q * (1 - m * prod_others) / np.clip(1 - m * prod_all, 1e-9, None)   # P(t_k = 1 | s, Y = 0)
    post = np.where(Y == 1, 1.0, post0)
    out = {
        "team outcome minus its mean": np.repeat(Y - Y.mean(), 4, 1),
        "rubric score only": imp * (q - qbar),
        "v7: outcome residual + importance x own score": (Y - m * prod_all) + imp * (q - qbar),
        "posterior of own correctness given scores and outcome": imp * (post - post.mean(0, keepdims=True)),
    }
    oracle = imp * (T - T.mean(0, keepdims=True))
    return out, oracle, T


def report(name, tasks, q, m):
    out, oracle, T = credits(tasks, q, m)
    hop = np.array([t["hop"] for t in tasks])
    print(f"  -- {name}")
    for label, A in out.items():
        r = np.corrcoef(A.ravel(), oracle.ravel())[0, 1]
        boots = []
        for _ in range(1000):
            idx = rng.integers(0, len(tasks), len(tasks))
            a, o = A[idx].ravel(), oracle[idx].ravel()
            if a.std() > 0 and o.std() > 0:
                boots.append(np.corrcoef(a, o)[0, 1])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        mask = hop
        auc = roc_auc_score(T[mask], A[mask]) if len(set(T[mask])) == 2 else float("nan")
        print(f"     {label:<55} corr with oracle credit {r:5.2f} [{lo:5.2f}, {hi:5.2f}]   AUC on hop parts {auc:.2f}")


for base in ("qwen35_9b", "gemma4_12b"):
    tasks, fit = load(base)
    w = np.array(fit["weights"])
    m = float(fit["m"])
    L = np.array([t["l"] for t in tasks])
    T = np.array([t["t"] for t in tasks])
    Y = np.array([t["Y"] for t in tasks])
    print(f"== {base}: {len(tasks)} tasks, EM {Y.mean():.2f}, parts fine {T.mean():.3f}, "
          f"hop parts right {T[np.array([t['hop'] for t in tasks])].mean():.3f}")
    q_fit = sig(w[0] + L @ w[1:])
    report("rubric model fitted from team outcomes only (the registered fit)", tasks, q_fit, m)
    q_raw = np.clip(np.array([t["s0"] for t in tasks]), 1e-3, 1 - 1e-3)
    report("raw probe score, m from the registered fit", tasks, q_raw, m)
    # what a correctly calibrated rubric model would give: leave-one-task-out logistic regression on gold labels
    q_cal = np.zeros_like(q_raw)
    X = L.reshape(-1, L.shape[-1])
    yv = T.ravel()
    task_of = np.repeat(np.arange(len(tasks)), 4)
    for i in range(len(tasks)):
        tr = task_of != i
        if len(set(yv[tr])) < 2:
            q_cal[i] = yv[tr].mean()
            continue
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], yv[tr])
        q_cal[i] = clf.predict_proba(X[~tr])[:, 1]
    q_cal = np.clip(q_cal, 1e-3, 1 - 1e-3)
    m_cal = float(np.clip(Y.mean() / max(1e-9, np.mean(T.prod(1))), 0.01, 0.99))
    report(f"rubric model calibrated on gold part labels, left-out task (upper reference), m={m_cal:.2f}", tasks, q_cal, m_cal)
    # information of the probe about the part, in bits, with the calibrated model
    p = T.mean()
    H = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    ce = -np.mean(T * np.log2(q_cal) + (1 - T) * np.log2(1 - q_cal))
    print(f"  entropy of 'part fine' {H:.3f} bits; left after reading the probe {ce:.3f} bits; "
          f"the probe carries {max(0.0, H - ce):.3f} bits; the outcome Y=1 settles all four parts")
