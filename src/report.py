"""Tables and figures from the saved trips. Needs no API key and no simulator.

    python src/report.py            # writes results/report.md and results/figures/
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from limp import LEGS, STRENGTH, injury

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOUR = {"tabpfn": "#257de0", "kriging": "#f47230", "lgb": "#00b894", "mlp": "#f2a600"}
NAME = {"tabpfn": "TabPFN-4, defaults", "kriging": "Gaussian process, tuned", "lgb": "LightGBM, tuned", "mlp": "Neural network, tuned",
        "forest": "Extra trees, tuned", "leg-log": "Leg lookup from the same trips*", "leg-sweep": "Leg lookup from the sweep*",
        "usual": "Usual gait", "robust": "Best single gait (sweep)", "list": "List of proven gaits (sweep)", "gp": "Gaussian-process search (sweep)",
        "tabpfn-numb": "TabPFN-4 without the march", "tabpfn-rows": "TabPFN-4, shared table", "kriging-rows": "Gaussian process, shared table"}
RIVALS = ["kriging", "lgb", "forest", "mlp"]
PARTS = {"dev": {100: [0, 1], 25: [0]}, "test": {100: [2, 3, 4, 5, 6], 25: [8, 9, 10]}}


class Trips:
    def __init__(self, which):
        self.folder, self.parts = Path("results/limp") / which, PARTS[which]
        self.rng = np.random.default_rng(0)

    def read(self, method, robots=None, part=0, value="arrived"):
        """One mean per robot."""
        name = method + (f"_log{robots}" if robots else "") + (f"_part{part}" if part else "")
        path = self.folder / f"{name}.parquet"
        return pd.read_parquet(path).groupby("robot")[value].mean() if path.exists() else None

    def grid(self, method, robots=None):
        """logs x robots, or 1 x robots for methods that do not use a log."""
        got = [self.read(method, robots, p) for p in (self.parts[robots] if robots else [0])]
        got = [g for g in got if g is not None]
        return np.stack(got) if got else None

    def gap(self, a, b, draws=4000):
        """Mean difference with a 95% interval over robots, and over logs when both have several."""
        paired = len(a) == len(b)
        d = a - b if paired else a - b.mean(0, keepdims=True)
        n_logs, n_robots = d.shape
        out = np.empty(draws)
        for i in range(draws):
            out[i] = d[self.rng.integers(0, n_logs, n_logs)][:, self.rng.integers(0, n_robots, n_robots)].mean()
        return d.mean(), *np.percentile(out, [2.5, 97.5])

    def interval(self, a, draws=4000):
        return self.gap(a, np.zeros_like(a), draws)


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_axisbelow(True)


def bars(trips, path):
    rows = [(m, trips.grid(m, 100)) for m in ["tabpfn", *RIVALS, "leg-log"]] + [(m, trips.grid(m)) for m in ("leg-sweep", "list", "gp", "robust", "usual")]
    rows = sorted([(m, *trips.interval(g)) for m, g in rows if g is not None], key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    for i, (m, mean, lo, hi) in enumerate(rows):
        ax.barh(i, 100 * mean, height=0.6, color=COLOUR["tabpfn"] if m == "tabpfn" else "#b9bec5")
        ax.plot([100 * lo, 100 * hi], [i, i], color=INK, lw=1.2)
        ax.text(100 * hi + 1, i, f"{100 * mean:.0f}%", va="center", fontsize=9.5, color=INK, fontweight="bold" if m == "tabpfn" else "normal")
    ax.set_yticks(range(len(rows)), [NAME[m] for m, *_ in rows])
    style(ax)
    ax.tick_params(axis="y", colors=INK)
    ax.set_xlim(0, 100)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_xlabel("parcels delivered, %   (line: 95% interval)   * is told which leg is weak in its examples", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def curve(trips, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    ends = []
    for m in ("lgb", "mlp", "kriging", "tabpfn"):
        pts = [(n, trips.grid(m, r)) for n, r in ((200, 25), (800, 100), (9600, None))]
        pts = [(n, 100 * g.mean()) for n, g in pts if g is not None]
        ax.plot(*zip(*pts), color=COLOUR[m], lw=2, marker="o", ms=8, mec="white", mew=1.5, label=NAME[m], zorder=4 if m == "tabpfn" else 3)
        ends.append((m, pts))
    for m, dy, va in (("leg-sweep", 0.8, "bottom"), ("robust", -0.8, "top")):
        g = trips.grid(m)
        if g is not None:
            ax.axhline(100 * g.mean(), color=MUTED, lw=1.5, dashes=(6, 4), zorder=1)
            ax.text(178 if m == "leg-sweep" else 2750, 100 * g.mean() + dy, f"{'Leg lookup (sweep)*' if m == 'leg-sweep' else 'Best single gait (sweep)'} {100 * g.mean():.0f}%", fontsize=8.5, color=MUTED, ha="left" if m == "leg-sweep" else "center", va=va)
    for n, y in ends[-1][1][:-1]:
        ax.text(n, y + 1.6, f"{y:.0f}%", ha="center", fontsize=9.5, color=INK, fontweight="bold", zorder=5)
    last = sorted([(pts[-1][1], m) for m, pts in ends if m in ("tabpfn", "lgb")])
    for (y, m), dy in zip(last, (-0.7, 0.7)):  # both ends are labelled: they are about level here
        ax.text(10700, y + dy, f"{y:.0f}%", va="center", fontsize=9.5, color=INK, fontweight="bold" if m == "tabpfn" else "normal")
    ax.set_xscale("log")
    ax.set_xticks([200, 800, 9600], ["200", "800", "9,600"])
    ax.minorticks_off()
    ax.set_xlim(170, 13500)
    ax.set_ylim(40, 90)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    style(ax)
    ax.set_xlabel("past trips in the log", color=MUTED, fontsize=9)
    ax.set_ylabel("parcels delivered, %", color=MUTED, fontsize=9)
    order = ["tabpfn", "kriging", "lgb", "mlp"]
    lines = dict(zip([l.get_label() for l in ax.get_lines()], ax.get_lines()))
    ax.legend([lines[NAME[m]] for m in order], [NAME[m] for m in order], frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pct(x):
    return f"{100 * x:.1f}%"


def points(g):
    return f"{100 * g[0]:+.1f} [{100 * g[1]:+.1f}, {100 * g[2]:+.1f}]"


def report(which):
    t = Trips(which)
    main = t.grid("tabpfn", 100)
    robots = t.read("tabpfn", 100, t.parts[100][0]).index
    out = [f"# Results on the {which} robots", "",
           f"{main.shape[1]} robots with one weak leg, 8 trips each. Gaps are TabPFN-4 minus the other method, in points, with 95% intervals.", "",
           f"## 800 logged trips, {len(main)} separate logs", "", "| Method | Delivered | TabPFN-4 minus it |", "|---|---|---|", f"| **{NAME['tabpfn']}** | **{pct(main.mean())}** | |"]
    best = max((m for m in RIVALS if t.grid(m, 100) is not None), key=lambda m: t.grid(m, 100).mean())
    for m in [*RIVALS, "leg-log"]:
        g = t.grid(m, 100)
        if g is not None:
            a = main[: len(g)]
            out.append(f"| {NAME[m]}{' (best rival)' if m == best else ''} | {pct(g.mean())} | {points(t.gap(a, g))} |")
    for m in ("leg-sweep", "list", "gp", "robust", "usual"):
        g = t.grid(m)
        if g is not None:
            out.append(f"| {NAME[m]} | {pct(g.mean())} | {points(t.gap(main, g))} |")
    out += ["", "\\* The leg lookups are given the weak leg's name for the robots they learn from. No other method is.", "",
            f"Gap to the best rival ({NAME[best]}) in each log: " + ", ".join(f"{100 * d:+.1f}" for d in (main - t.grid(best, 100)).mean(1)) + "."]
    out += ["", "## How many past trips are needed", "", "| Method | 200 trips | 800 trips | 9,600 trips |", "|---|---|---|---|"]
    for m in ("tabpfn", "kriging", "lgb", "mlp"):
        out.append(f"| {NAME[m]} | " + " | ".join(pct(g.mean()) if (g := t.grid(m, r)) is not None else "" for r in (25, 100, None)) + " |")
    for r, label in ((25, "200"), (None, "9,600")):
        a = t.grid("tabpfn", r)
        have = [m for m in ("kriging", "lgb", "mlp") if t.grid(m, r) is not None]
        if a is not None and have:
            out += ["", f"With {label} trips, TabPFN-4 minus: " + "; ".join(f"{NAME[m]} {points(t.gap(a, t.grid(m, r)))}" for m in have) + "."]
    out += ["", "## What the march and the shared table are worth (800 trips)", "", "| Change | Delivered | Gain |", "|---|---|---|"]
    for a, b in (("tabpfn", "tabpfn-numb"), ("tabpfn-rows", "tabpfn"), ("kriging-rows", "kriging"), ("tabpfn-rows", "kriging-rows")):
        x, y = t.grid(a, 100), t.grid(b, 100)
        if x is not None and y is not None:
            n = min(len(x), len(y))
            out.append(f"| {NAME[a]}, against {NAME[b]} | {pct(x[:n].mean())} against {pct(y[:n].mean())} | {points(t.gap(x[:n], y[:n]))} |")
    leg = np.array([injury(r)[0] for r in robots])
    cols = [("usual", None), ("robust", None), ("leg-sweep", None), (best, 100), ("tabpfn", 100)]
    cols = [(m, t.grid(m, r).mean(0)) for m, r in cols if t.grid(m, r) is not None]
    out += ["", "## By weak leg (800 trips)", "", "| Weak leg | Strength left | Robots | " + " | ".join(NAME[m] for m, _ in cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for l in LEGS:
        out.append(f"| {l} | {STRENGTH[l][0]:.0%} to {STRENGTH[l][1]:.0%} | {(leg == l).sum()} | " + " | ".join(pct(v[leg == l].mean()) for _, v in cols) + " |")
    figures = Path("results/figures")
    figures.mkdir(parents=True, exist_ok=True)
    tag = "" if which == "test" else f"-{which}"
    bars(t, figures / f"methods{tag}.png")
    curve(t, figures / f"log-size{tag}.png")
    Path(f"results/report{tag}.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=PARTS, default="test")
    report(ap.parse_args().set)
