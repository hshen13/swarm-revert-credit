"""Figure: share of wave-1 evidence holders that write the exact span of their hop, per training update.

Input: data/holder_rate.txt, the saved output of amend/claude_holder_rate.py run on the server (2026-12-02) over
the training rollouts of S (ours), BL-MAGRPO-8, BL-CCPO, BL-SHARP, BL-MaxRL, BL-DrMAS-r2, BL-MAPPO, BL-COSAC, BL-ATGRPO-8 and BL-LEAD-8 (appended 2026-12-02 15Z to 2026-12-03 20:40Z; COSAC stopped after 3 updates, its update-4 rollout is shown; AT-GRPO stopped after 6). Gold hops label outputs only.
Output: figs/holder_rate.pdf (one column wide)."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
text = (ROOT / "data/holder_rate.txt").read_text()
series, cur = {}, None
for line in text.splitlines():
    if line.startswith("../results"):
        cur = line.rstrip("/").split("/")[-1]
        series[cur] = {}
    m = re.match(r"\s+u(\d+): holder outputs \d+\s+exact ([\d.]+)", line)
    if m and cur:
        series[cur][int(m.group(1))] = float(m.group(2))

# Okabe-Ito colors; marker and line style give a second code for grayscale.
style = {
    "S": ("Revert credit", "#0072B2", "o", "-"),
    "BL-CCPO": ("CCPO", "#E69F00", "s", "--"),
    "BL-SHARP": ("SHARP", "#009E73", "^", "-."),
    "BL-MAGRPO-8": ("MAGRPO", "#CC79A7", "D", ":"),
    "BL-MaxRL": ("MaxRL", "#D55E00", "v", (0, (4, 1, 1, 1))),
    "BL-DrMAS-r2": ("Dr. MAS", "#56B4E9", "P", (0, (1, 1))),
    "BL-MAPPO": ("MAPPO", "#000000", "X", (0, (5, 2))),
    "BL-COSAC": ("COSAC", "#999999", "*", (0, (3, 1, 1, 1, 1, 1))),
    "BL-ATGRPO-8": ("AT-GRPO", "#882255", "h", (0, (2, 1, 2, 3))),
    "BL-LEAD-8": ("LEAD-RL", "#44AA99", "<", (0, (6, 2))),
}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 9, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.03, 1.85))
for key in ("S", "BL-CCPO", "BL-SHARP", "BL-MaxRL", "BL-MAGRPO-8", "BL-DrMAS-r2", "BL-MAPPO", "BL-ATGRPO-8", "BL-LEAD-8",
            "BL-COSAC"):
    label, color, marker, ls = style[key]
    xs = sorted(series[key])
    ax.plot(xs, [series[key][x] for x in xs], color=color, marker=marker, ls=ls, lw=1.2, ms=3.5, label=label)
ax.set_xlabel("Training update")
ax.set_ylabel("Exact-span share")
ax.set_xticks(range(1, 9))
lo = min(min(v.values()) for v in series.values())
hi = max(max(v.values()) for v in series.values())
ax.set_ylim(lo - 0.02, hi + 0.02)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8, handlelength=2.2)
fig.tight_layout(pad=0.2)
(ROOT / "figs").mkdir(exist_ok=True)
fig.savefig(ROOT / "figs/holder_rate.pdf", bbox_inches="tight")
fig.savefig(ROOT / "figs/holder_rate.png", dpi=200, bbox_inches="tight")
print({k: [series[k][x] for x in sorted(series[k])] for k in series})
