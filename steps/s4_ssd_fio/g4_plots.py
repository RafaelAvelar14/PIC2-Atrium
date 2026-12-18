#!/usr/bin/env python3
"""G4 figures from g4.csv. Usage: python3 g4_plots.py g4.csv [outdir]
Writes g4_overview.png (to look at) and g4_overview.pdf (vector, for the thesis)."""
import os, sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv = sys.argv[1] if len(sys.argv) > 1 else "g4.csv"
out = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(csv))
d = pd.read_csv(csv)
d["bs_kb"] = d["bs"].str[:-1].astype(int)
d["inflight"] = d["qd"] * d["jobs"]

MODES = ["irq", "sqpoll", "iopoll"]
COL = {"irq": "#257de0", "sqpoll": "#f47230", "iopoll": "#00b894"}   # validated categorical slots 1-3
MRK = {"irq": "o", "sqpoll": "s", "iopoll": "^"}                       # secondary encoding
BSCOL = {4: "#84b9f3", 16: "#519ced", 64: "#2370cd", 256: "#0e3d7e"}   # ordinal blue ramp
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(10, 7.2))

def style(a, title):
    a.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")
    a.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)

# (a) 4 KB, ONE job (one core): IOPS vs queue depth
a = ax[0, 0]
for m in MODES:
    s = d[(d.bs == "4k") & (d.jobs == 1) & (d["mode"] == m)].sort_values("qd")
    a.plot(s.qd, s.iops / 1e3, color=COL[m], marker=MRK[m], ms=6, lw=2, label=m)
a.axhline(713, color=INK2, ls="--", lw=1)
a.text(1.05, 690, "SSD ceiling ≈ 713k IOPS", color=INK2, fontsize=8, va="top")
a.set_xscale("log", base=2); a.set_xticks([1, 4, 16, 64, 256]); a.set_xticklabels([1, 4, 16, 64, 256])
a.set_xlabel("queue depth (1 job = 1 core)"); a.set_ylabel("thousand IOPS")
a.legend(frameon=False, loc="center right"); style(a, "(a) 4 KB reads: one core reaches the SSD ceiling")

# (b) bandwidth vs requests in flight, per block size (irq, 1 job)
a = ax[0, 1]
for kb in [4, 16, 64, 256]:
    s = d[(d.bs_kb == kb) & (d.jobs == 1) & (d["mode"] == "irq")].sort_values("qd")
    a.plot(s.qd, s.bw_MBps / 1e3, color=BSCOL[kb], marker="o", ms=5, lw=2, label=f"{kb} KB")
a.axhline(7.2, color=INK2, ls="--", lw=1)
a.text(1.05, 7.0, "≈ 7.2 GB/s (PCIe 4.0 x4)", color=INK2, fontsize=8, va="top")
a.set_xscale("log", base=2); a.set_xticks([1, 4, 16, 64, 256]); a.set_xticklabels([1, 4, 16, 64, 256])
a.set_ylim(0, 8); a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.36), title="block size", title_fontsize=8)
a.set_xlabel("queue depth (irq, 1 job)"); a.set_ylabel("GB/s")
style(a, "(b) From 16 KB up, bandwidth is the limit")

# (c) QD1 latency per block size and mode
a = ax[1, 0]
sizes = [4, 16, 64, 256]; w = 0.26
for i, m in enumerate(MODES):
    s = d[(d.qd == 1) & (d.jobs == 1) & (d["mode"] == m)].set_index("bs_kb").loc[sizes]
    xs = [k + (i - 1) * w for k in range(len(sizes))]
    bars = a.bar(xs, s.lat_mean_us, width=w - 0.03, color=COL[m], label=m)
    for x, v in zip(xs, s.lat_mean_us):
        a.text(x, v + 3, f"{v:.0f}", ha="center", fontsize=7, color=INK)
a.set_xticks(range(len(sizes))); a.set_xticklabels([f"{k} KB" for k in sizes])
a.set_ylabel("mean latency (µs)"); a.legend(frameon=False, loc="upper left")
style(a, "(c) One read at a time (QD1): polling saves 9–70 µs")

# (d) latency vs throughput, 4 KB, all points
a = ax[1, 1]
for m in MODES:
    s = d[(d.bs == "4k") & (d["mode"] == m)].sort_values("iops")
    a.scatter(s.iops / 1e3, s.lat_mean_us, color=COL[m], marker=MRK[m], s=28,
              edgecolors="white", linewidths=0.8, label=m, zorder=3)
a.set_yscale("log"); a.set_xlabel("thousand IOPS (4 KB, all QD × jobs)"); a.set_ylabel("mean latency (µs, log)")
a.axvline(713, color=INK2, ls="--", lw=1)
a.text(700, 2000, "past the ceiling, more\nrequests only add latency", color=INK2, fontsize=8, ha="right")
a.legend(frameon=False, loc="upper left"); style(a, "(d) 4 KB: latency vs throughput")

fig.suptitle("G4 – Kingston FURY Renegade 1 TB, io_uring, O_DIRECT random reads (sydney)",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(out, f"g4_overview.{ext}"), dpi=160)
print("written:", os.path.join(out, "g4_overview.png/.pdf"))
