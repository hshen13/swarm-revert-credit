"""Read-only (CPU). Cumulative within-rollout law (set W4/W5, sealed 2026-12-02/03).

Law: the log-odds of the exact class among wave-1 holder outputs at update k, measured against update 1, equals
    c * C_k,   C_k = sum_{j<k} r_within(j),
with r_within(j) as printed by claude_contrast.py (within-rollout exact credit over the update's RMS credit) and the
exact share as in claude_holder_rate.py. Retro c = 0.64 (seven finished arms plus COSAC u1-u3).

For each arm: K = min(7, the largest k whose update_k/rollout.json exists and whose r_within(1..k-1) are all printed).
Residual(k) = logit(share_k) - logit(share_1) - 0.64 * C_k for k = 2..K; prints each and their mean.
Also fits c through the origin on the arm's points.
Usage (from code/): PYTHONPATH=. .venv/bin/python ../amend/claude_cumlaw.py <arm folder> [...]"""
import math, re, subprocess, sys
from pathlib import Path

C_RETRO = 0.64
HERE = Path(__file__).resolve().parent
folders = [Path(a) for a in sys.argv[1:]]
sys.argv = sys.argv[:1]
sys.path.insert(0, str(HERE))
import claude_contrast as cc  # noqa: E402  (empty argv: defines helpers only)

lg = lambda p: math.log(p / (1 - p))
for folder in folders:
    out = subprocess.run([sys.executable, str(HERE / "claude_contrast.py"), str(folder)], capture_output=True,
                         text=True, check=True).stdout
    rw, share = {}, {}
    for line in out.splitlines():
        m = re.match(r"\S+ u(\d+): .*r_within ([+-]?[\d.na]+) \| exact share ([\d.]+)", line)
        if m:
            rw[int(m[1])], share[int(m[1])] = float(m[2]), float(m[3])
    K = 1
    for k in range(2, 8):
        if all(j in rw for j in range(1, k)) and (folder / f"update_{k}" / "rollout.json").exists():
            if k not in share:
                share[k] = cc.share_exact(folder, k)
            K = k
        else:
            break
    if K < 3:
        print(f"CUMLAW {folder.name}: K={K}, fewer than two points; not scored")
        continue
    C, res, pts = 0.0, [], []
    for k in range(2, K + 1):
        C += rw[k - 1]
        y = lg(share[k]) - lg(share[1])
        res.append(y - C_RETRO * C)
        pts.append((C, y))
        print(f"{folder.name} k{k}: C {C:+.3f} | share {share[k]:.3f} | dlogit {y:+.3f} | pred {C_RETRO * C:+.3f} | "
              f"resid {res[-1]:+.3f}")
    den = sum(c * c for c, _ in pts)
    c_own = sum(c * y for c, y in pts) / den if den > 0 else float("nan")
    print(f"CUMLAW {folder.name}: K={K} | C_K {C:+.3f} | mean resid {sum(res) / len(res):+.3f} | own c {c_own:+.3f}")
