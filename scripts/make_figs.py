#!/usr/bin/env python3
"""Render the three charts used in this repository.

Usage: python3 scripts/make_figs.py data figures

Input CSV files (in data/):
  B8a-stage-medians.csv   per-stage time for three configurations (medians of 264 conditions)
  B8b-016-eight.csv       eight configurations on 64 matched conditions
  B8c-stationary.csv      max forward distance for 192 stopped-vehicle conditions
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#9aa0a6",
    "axes.labelcolor": "#3c4043",
    "xtick.color": "#3c4043",
    "ytick.color": "#3c4043",
    "axes.grid": False,
    "figure.dpi": 160,
    "savefig.facecolor": "white",
})
INK = "#202124"
SUB = "#5f6368"
GRID = "#e3e5e8"

# configuration colors
C_BF16 = "#8a8f98"
C_FP8 = "#2f7fd1"
C_FP4 = "#2a9d8f"
C_MIX = "#c8553d"

# stage colors
C_IN = "#b7bcc4"
C_PRE = "#2f7fd1"
C_DEC = "#2a9d8f"
C_OTH = "#e0a23c"


def read_csv(name):
    with open(DATA / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- figure 1
def fig_stages():
    rows = {r["mode"]: r for r in read_csv("B8a-stage-medians.csv")}
    order = [
        ("bf16", "BF16"),
        ("decode4", "FP4 decode"),
        ("compact_prefill8_decode4", "FP8 prefill\n+ FP4 decode"),
    ]
    stages = [
        ("input_s", "Input prep", C_IN),
        ("prefill_s", "Prefill", C_PRE),
        ("decode_s", "Reasoning decode", C_DEC),
        ("residual_s", "Vision encoder, trajectory expert, other", C_OTH),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    ys = [2, 1, 0]
    for y, (mode, label) in zip(ys, order):
        r = rows[mode]
        left = 0.0
        for key, _, color in stages:
            v = float(r[key])
            ax.barh(y, v, left=left, height=0.56, color=color,
                    edgecolor="white", linewidth=2)
            if v >= 0.9:
                tc = "white" if color in (C_PRE, C_DEC) else INK
                ax.text(left + v / 2, y, f"{v:.2f}", ha="center", va="center",
                        color=tc, fontsize=11.5)
            left += v
        wall = float(r["wall_s"])
        ax.text(left + 0.18, y, f"total {wall:.2f} s", ha="left", va="center",
                color=INK, fontsize=12.5, fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in order], fontsize=12)
    ax.set_xlim(0, 16.2)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel("Time per inference (s, median of 264 conditions)")
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in stages]
    ax.legend(handles, [n for _, n, _ in stages], loc="upper center",
              bbox_to_anchor=(0.46, 1.2), ncol=4, frameon=False, fontsize=11,
              handlelength=1.2, columnspacing=1.4)
    fig.text(0.012, 0.012,
             "Bars stack per-stage medians, so they differ slightly from the total (median of per-inference sums).",
             fontsize=9.5, color=SUB)
    fig.subplots_adjust(left=0.165, right=0.985, top=0.86, bottom=0.2)
    fig.savefig(OUT / "fig1_stages.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def fig_eight():
    rows = read_csv("B8b-016-eight.csv")
    names = {
        ("factorial", "prefill8"): ("FP8 prefill", C_FP8),
        ("decode8_only", "decode8"): ("FP8 decode", C_FP8),
        ("shared8", "decode8_shared"): ("FP8 decode (shared weights)", C_FP8),
        ("factorial", "decode4"): ("FP4 decode (round-to-nearest)", C_FP4),
        ("calibrated4", "decode4"): ("FP4 decode (calibrated)", C_FP4),
        ("shared8", "prefill8_decode8_shared"): ("FP8 prefill + FP8 decode", C_MIX),
        ("factorial", "prefill8_decode4"): ("FP8 prefill + FP4 (round-to-nearest)", C_MIX),
        ("deployment", "compact_prefill8_decode4"):
            ("FP8 prefill + FP4 (calibrated)", C_MIX),
    }
    items = []
    for r in rows:
        label, color = names[(r["phase"], r["mode"])]
        items.append(dict(label=label, color=color,
                          wall=float(r["wall_p50_s"]),
                          bf=float(r["bf16_wall_p50_s"]),
                          p50=float(r["shift_p50_m"]) * 100,
                          p90=float(r["shift_p90_m"]) * 100))
    items.sort(key=lambda d: -d["wall"])
    n = len(items)
    ys = list(range(n, 0, -1))
    bf = sum(d["bf"] for d in items) / n

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 5.4), sharey=True,
                                 gridspec_kw={"width_ratios": [1.15, 1]})
    # left: time
    a1.barh(n + 1, bf, height=0.56, color=C_BF16)
    a1.text(bf + 0.12, n + 1, f"{bf:.2f}", va="center", color=INK, fontsize=11)
    for y, d in zip(ys, items):
        a1.barh(y, d["wall"], height=0.56, color=d["color"])
        a1.text(d["wall"] + 0.12, y, f"{d['wall']:.2f}", va="center",
                color=INK, fontsize=11)
    a1.set_xlim(0, 13.6)
    a1.set_xlabel("Time per inference (s, median)")
    a1.set_yticks([n + 1] + ys)
    a1.set_yticklabels(["BF16 (baseline)"] + [d["label"] for d in items],
                       fontsize=11.5)
    a1.xaxis.grid(True, color=GRID, linewidth=1)
    a1.set_axisbelow(True)
    a1.spines["left"].set_visible(False)
    a1.tick_params(axis="y", length=0)
    # right: trajectory shift
    for y, d in zip(ys, items):
        a2.plot([d["p50"], d["p90"]], [y, y], color=d["color"], linewidth=2,
                solid_capstyle="round")
        a2.plot(d["p50"], y, "o", color=d["color"], markersize=9,
                markeredgecolor="white", markeredgewidth=1.5)
        a2.plot(d["p90"], y, "|", color=d["color"], markersize=12,
                markeredgewidth=2)
        a2.text(d["p90"] + 0.5, y, f"{d['p50']:.1f} / {d['p90']:.1f}",
                va="center", color=INK, fontsize=11)
    a2.set_xlim(0, 26)
    a2.set_ylim(0.4, n + 1.6)
    a2.set_xlabel("Trajectory shift from BF16 (cm)")
    fig.text(0.985, 0.012, "Right: dot = median, bar = 90th percentile; labels are median / p90 (64 matched conditions)",
             ha="right", va="bottom", color=SUB, fontsize=9.5)
    a2.xaxis.grid(True, color=GRID, linewidth=1)
    a2.set_axisbelow(True)
    a2.spines["left"].set_visible(False)
    a2.tick_params(axis="y", length=0)
    a2.text(0.3, n + 1, "0 (baseline)", va="center", color=SUB, fontsize=11)
    fig.subplots_adjust(left=0.305, right=0.985, top=0.97, bottom=0.165,
                        wspace=0.06)
    fig.savefig(OUT / "fig2_eight_configs.png")
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
def fig_stop():
    name = "B8c-stationary.csv"
    rows = read_csv(name)
    xs = [float(r["bf16_max_forward_m"]) for r in rows]
    ysv = [float(r["compact_max_forward_m"]) for r in rows]
    nb = sum(x > 5 for x in xs)
    nc = sum(y > 5 for y in ysv)
    assert len(rows) == 192 and nb == 12 and nc == 11, (len(rows), nb, nc)
    flip = [(x, y) for x, y in zip(xs, ysv) if (x > 5) != (y > 5)]
    assert len(flip) == 1

    fig, ax = plt.subplots(figsize=(7.4, 7.0))
    lim = 11.2
    ax.plot([0, lim], [0, lim], color="#c4c7cc", linewidth=1.2, zorder=1)
    ax.axvline(5, color=SUB, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.axhline(5, color=SUB, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    keep = [(x, y) for x, y in zip(xs, ysv) if (x > 5) == (y > 5)]
    ax.scatter([p[0] for p in keep], [p[1] for p in keep], s=46, color=C_FP8,
               alpha=0.55, edgecolor="white", linewidth=0.8, zorder=3)
    fx, fy = flip[0]
    ax.scatter([fx], [fy], s=110, color=C_MIX, edgecolor="white",
               linewidth=1.5, zorder=4)
    ax.annotate("The one case that changed\nBF16 6.94 m -> 0.59 m",
                xy=(fx, fy), xytext=(7.35, 2.45), fontsize=11.5, color=INK,
                ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=SUB, linewidth=1,
                                shrinkA=2, shrinkB=7))
    ax.text(5.12, 0.25, "5 m", color=SUB, fontsize=10.5, va="bottom")
    ax.text(0.2, 5.12, "5 m", color=SUB, fontsize=10.5, va="bottom")
    ax.text(0.35, 10.55,
            f"Forecasts above 5 m (of 192)\nBF16: {nb}    FP8 + FP4: {nc}",
            fontsize=11.5, color=INK, va="top")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Max forward distance predicted by BF16 (m)")
    ax.set_ylabel("Max forward distance, FP8 prefill + FP4 decode (m)")
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    fig.text(0.012, 0.012,
             "Argoverse 2 Sensor Dataset (c) 2021 Argo AI, LLC / derived figure, CC BY-NC-SA 4.0",
             fontsize=9, color=SUB)
    fig.subplots_adjust(left=0.12, right=0.975, top=0.975, bottom=0.115)
    fig.savefig(OUT / "fig3_stop_scatter.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_stages()
    fig_eight()
    fig_stop()
    print("ok")
