"""Render the README figures (assets/*-{light,dark}.svg) from the record folders.

    .venv/bin/python tools/readme_figures.py      # needs matplotlib (not a project dependency)
"""
import glob, json, math, os, statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets")
RECORDS = [  # (label, folder)
    ("0", "20261017_r0"), ("1", "20261017_r1"), ("2", "20261017_r2"), ("3", "20261019_r3"),
    ("4", "20261030_r4"), ("5", "20261111_r5x8"), ("6", "20261111_r6"), ("7", "20261123_r7"),
    ("8", "20261223_r8"),
]
THEMES = {
    "light": dict(bg="#ffffff", ink="#0b0b0b", ink2="#52514e", muted="#8a8984", grid="#e6e5e0",
                  ramp=["#9ec5f4", "#86b6ef", "#5598e7", "#3987e5", "#256abf", "#184f95", "#0d366b", "#091f48"],
                  accent="#eb6834", target="#52514e"),
    "dark": dict(bg="#0d1117", ink="#f0efec", ink2="#c3c2b7", muted="#8a8984", grid="#2a2a28",
                 ramp=["#256abf", "#2a78d6", "#3987e5", "#5598e7", "#6da7ec", "#86b6ef", "#b7d3f6", "#d9eaff"],
                 accent="#d95926", target="#c3c2b7"),
}
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "tabrun", "font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 10})


def load(folder):
    seeds = []
    for s in sorted(glob.glob(os.path.join(ROOT, "records", folder, "seed*"))):
        c = json.load(open(os.path.join(s, "crossing.json")))
        clock = {}
        for line in open(os.path.join(s, "log.jsonl")):
            d = json.loads(line)
            clock[d["step"]] = d["time_s"]
        # As in the watcher, include the time until a checkpoint is visible.
        seen = {}
        for line in (Path(s) / "seen.txt").read_text().splitlines():
            name, when = line.split()
            seen.setdefault(name, float(when))
        curve = []
        for f in sorted(glob.glob(os.path.join(s, "eval-snap-step*.json"))):
            step = int(f[-11:-5])
            if step in clock:
                t = max(clock[step], seen.get(f"snap-step{step:06}.pt", 0))
                curve.append((t, step, json.load(open(f))["r"]))
        seeds.append(dict(c=c, curve=curve))
    return seeds


DATA = {lab: load(f) for lab, f in RECORDS}


def style(ax, th):
    ax.set_facecolor(th["bg"])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(th["grid"])
    ax.tick_params(colors=th["ink2"], length=0, pad=6)
    ax.grid(True, color=th["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(th["ink2"])
    ax.yaxis.label.set_color(th["ink2"])


def title(fig, th, main, sub):
    fig.text(0.015, 0.965, main, ha="left", va="top", fontsize=13, weight="bold", color=th["ink"])
    fig.text(0.015, 0.895, sub, ha="left", va="top", fontsize=9.5, color=th["ink2"])


def save(fig, name, mode):
    path = Path(OUT) / f"{name}-{mode}.svg"
    fig.savefig(path, facecolor=fig.get_facecolor(), metadata={"Date": None})
    # Matplotlib leaves spaces at the ends of SVG path segments.
    path.write_text("".join(line.rstrip() + "\n" for line in path.read_text().splitlines()))
    plt.close(fig)


def fig_records(mode):
    th = THEMES[mode]
    fig, ax = plt.subplots(figsize=(8.6, 3.9), facecolor=th["bg"])
    fig.subplots_adjust(left=0.10, right=0.98, top=0.78, bottom=0.14)
    style(ax, th)
    ax.grid(axis="x", visible=False)
    prev = None
    for i, (lab, _) in enumerate(RECORDS):
        t = [s["c"]["time_s"] / 3600 for s in DATA[lab]]
        m = st.mean(t)
        col = th["accent"] if i == len(RECORDS) - 1 else th["ramp"][i]
        # Mark the mean without implying a zero baseline on the log scale.
        ax.hlines(m, i - 0.34, i + 0.34, lw=4, color=col, zorder=2)
        ax.scatter([i + (j - (len(t) - 1) / 2) * 0.073 for j in range(len(t))], t, s=16, zorder=3,
                   color=th["bg"], edgecolor=th["ink2"], linewidth=0.8)
        txt = f"{m:.2f} h" if m >= 1 else f"{m * 60:.1f} min" if m * 60 < 10 else f"{m * 60:.0f} min"
        ax.text(i, max(t) * 1.13, txt, ha="center", va="bottom", fontsize=9.5, color=th["ink"], weight="bold")
        if prev:
            ax.text(i, max(t) * 1.62, f"−{(1 - m / prev) * 100:.0f}%", ha="center", va="bottom",
                    fontsize=8.5, color=th["ink2"])
        prev = m
    ax.set_xticks(range(len(RECORDS)), [f"record {l}" for l, _ in RECORDS])
    ax.set_ylabel("Time to reach CatBoost (log scale)")
    ax.set_yscale("log")
    ax.set_yticks([2 / 60, 5 / 60, 10 / 60, 20 / 60, 0.5, 1, 2, 4],
                  ["2 min", "5 min", "10 min", "20 min", "30 min", "1 h", "2 h", "4 h"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(1 / 60, 7)
    ax.set_xlim(-0.6, len(RECORDS) - 0.4)
    total = st.mean(s["c"]["time_s"] for s in DATA["0"]) / st.mean(s["c"]["time_s"] for s in DATA[RECORDS[-1][0]])
    title(fig, th, f"From 3.1 hours to {m * 60:.1f} minutes ({total:.0f}× faster)",
          "Lines show means, dots show seeds, and percentages show time saved since the previous record. Record 5 uses 8 seeds.")
    save(fig, "records", mode)


def fig_curves(mode):
    th = THEMES[mode]
    fig, ax = plt.subplots(figsize=(8.6, 4.4), facecolor=th["bg"])
    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.12)
    style(ax, th)
    for i, (lab, _) in enumerate(RECORDS):
        seeds = DATA[lab]
        mean_t = st.mean(s["c"]["time_s"] for s in seeds)
        rep = min(seeds, key=lambda s: abs(s["c"]["time_s"] - mean_t))  # most typical seed
        col = th["accent"] if i == len(RECORDS) - 1 else th["ramp"][i]
        for s in seeds:
            if s is not rep:
                x = [t / 60 for t, step, r in s["curve"] if step <= s["c"]["step"]]
                y = [r for t, step, r in s["curve"] if step <= s["c"]["step"]]
                ax.plot(x, y, color=col, lw=0.8, alpha=0.25, zorder=1)
        x = [t / 60 for t, step, r in rep["curve"] if step <= rep["c"]["step"]]
        y = [r for t, step, r in rep["curve"] if step <= rep["c"]["step"]]
        ax.plot(x, y, color=col, lw=2, zorder=3, solid_capstyle="round")
        ax.scatter([x[-1]], [y[-1]], s=40, color=col, edgecolor=th["bg"], linewidth=2, zorder=4)
        ax.annotate(lab, (x[-1], y[-1]), xytext=(0, -14), textcoords="offset points", ha="center",
                    fontsize=9, weight="bold", color=th["ink"])
    ax.axhline(1.0, color=th["target"], lw=1, ls=(0, (4, 3)), zorder=2)
    ax.text(0.52, 0.988, "CatBoost (r = 1)", color=th["ink2"], fontsize=9, va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.5, 300)
    ax.set_yscale("log")
    ax.set_ylim(0.91, max(2.5, ax.dataLim.ymax * 1.04))
    ax.set_yticks([1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ticks = [0.5, 1, 2, 5, 10, 20, 30, 60, 120, 240]
    ax.set_xticks(ticks)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 60:.0f} h" if v >= 60 else "30 s" if v == 0.5 else f"{v:.0f} min"))
    ax.set_xlabel("Elapsed training time (log scale)")
    ax.set_ylabel("Error ratio r (log scale)")
    title(fig, th, "Time to reach the CatBoost target",
          "Bold lines show the seed closest to each record’s mean time. Faint lines show the other seeds.")
    save(fig, "curves", mode)


def fig_slices(mode):
    th = THEMES[mode]
    label, folder = RECORDS[-1]
    seeds = DATA[label]
    n = json.load(open(glob.glob(os.path.join(ROOT, "records", folder, "seed0/eval-snap-*.json"))[0]))["n_by_slice"]
    order = [("all", "all tasks"), ("multiclass", "multiclass"), ("binary", "binary"),
             ("tiny", "tiny"), ("small", "small"), ("medium", "medium"), ("large", "large"),
             ("random", "iid split"), ("grouped", "grouped split"), ("temporal", "temporal split")]
    fig, ax = plt.subplots(figsize=(8.6, 4.2), facecolor=th["bg"])
    fig.subplots_adjust(left=0.2, right=0.97, top=0.8, bottom=0.12)
    style(ax, th)
    ax.grid(axis="y", visible=False)
    for i, (k, lab) in enumerate(order):
        v = [s["c"]["r_by_slice"][k] for s in seeds]
        m = st.mean(v)
        col = th["accent"] if m < 1 else th["ramp"][4]
        ax.plot([min(v), max(v)], [i, i], color=col, lw=2, alpha=0.35, solid_capstyle="round")
        ax.scatter(v, [i] * len(v), s=10, color=col, alpha=0.6, zorder=3)
        ax.scatter([m], [i], s=60, color=col, edgecolor=th["bg"], linewidth=2, zorder=4)
        ax.text(1.215, i, f"{m:.3f}", va="center", ha="right", fontsize=9, color=th["ink"], weight="bold")
    ax.axvline(1, color=th["target"], lw=1, ls=(0, (4, 3)))
    ax.set_yticks(range(len(order)), [f"{lab}  ({n[k]})" for k, lab in order])
    ax.invert_yaxis()
    ax.set_xlim(0.8, 1.22)
    ax.set_xlabel("Error ratio r (lower is better)")
    title(fig, th, f"Record {label} at the first passing checkpoint of each seed",
          "Large dots show mean r. Small dots show individual seeds. Counts refer to datasets.")
    save(fig, "slices", mode)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for mode in THEMES:
        fig_records(mode)
        fig_curves(mode)
        fig_slices(mode)
    print("wrote", sorted(os.listdir(OUT)))
