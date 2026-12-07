"""Matplotlib plots generated *only* from evaluation results (no fabricated data)."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .runner import AgentResult

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 200, "font.size": 10, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]
COMP_ORDER = ["survival", "station_keeping", "fuel", "close_approach", "sensing", "collision"]


def _avail(res: Mapping[str, AgentResult]) -> List[str]:
    return [n for n, r in res.items() if r.available]


def _footer(fig, res: Mapping[str, AgentResult], extra: str = "") -> None:
    un = [f"{n} (unavailable: {r.reason[:60]})" for n, r in res.items() if not r.available]
    txt = extra
    if un:
        txt += ("\n" if txt else "") + "Not plotted: " + "; ".join(un)
    if txt:
        fig.text(0.01, 0.005, txt, fontsize=6.5, color="#555", va="bottom")


def _save(fig, outdir: str, name: str) -> str:
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, name)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def _bar(res, outdir, fname, title, ylabel, getter, ci_getter=None, fmt="{:.3g}", ylim=None, extra="") -> str:
    names = _avail(res)
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(names) + 2), 4.2))
    vals = np.array([getter(res[n].metrics) for n in names], float)
    x = np.arange(len(names))
    if ci_getter:
        ci = np.array([ci_getter(res[n].metrics) for n in names], float)
        err = np.vstack([np.clip(vals - ci[:, 0], 0, None), np.clip(ci[:, 1] - vals, 0, None)])
        err = np.nan_to_num(err)
    else:
        err = None
    bars = ax.bar(x, np.nan_to_num(vals), color=PALETTE[:len(names)], yerr=err, capsize=3, edgecolor="k", linewidth=.5)
    for b, v in zip(bars, vals):
        ax.annotate("n/a" if not np.isfinite(v) else fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8, xytext=(0, 3), textcoords="offset points")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_title(title); ax.set_ylabel(ylabel)
    if ylim: ax.set_ylim(*ylim)
    n_ep = res[names[0]].metrics["n_episodes"] if names else 0
    _footer(fig, res, f"Error bars: 95% CI; {n_ep} fixed-seed test episodes per agent. {extra}")
    fig.subplots_adjust(bottom=0.28)
    return _save(fig, outdir, fname)


def plot_survival(res, outdir):
    return _bar(res, outdir, "01_survival_rate.png", "Survival rate (episodes without collision)", "Survival rate [%]",
                lambda m: 100 * m["survival_rate"]["value"], lambda m: tuple(100 * c for c in m["survival_rate"]["ci95"]),
                "{:.1f}%", (0, 105), "CI: Wilson.")


def plot_collisions(res, outdir):
    return _bar(res, outdir, "02_collisions_per_1000_threats.png", "Collisions per 1,000 threats", "collisions / 1,000 threats",
                lambda m: m["collisions_per_1000_threats"]["value"], lambda m: m["collisions_per_1000_threats"]["ci95"],
                "{:.1f}", None, "CI: bootstrap over episodes.")


def plot_dv(res, outdir):
    return _bar(res, outdir, "03_total_delta_v.png", "Delta-v used per episode (mean; total over all episodes in labels)",
                "Delta-v per episode [m/s]", lambda m: m["total_dv"]["per_episode"]["mean"], lambda m: m["total_dv"]["ci95_mean"],
                "{:.2f}", None, "Total Δv over the whole evaluation is in results/*.csv.")


def plot_miss(res, outdir, hard_body: float = 15.0):
    names = [n for n in _avail(res) if res[n].metrics["miss_distance"]["n"] > 0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    data = [np.concatenate([np.asarray(r.miss_distances, float) for r in res[n].records]) for n in names]
    if names:
        bp = a1.boxplot(data, tick_labels=names, showfliers=True, patch_artist=True, flierprops=dict(markersize=2, alpha=.4))
        for p, c in zip(bp["boxes"], PALETTE):
            p.set_facecolor(c); p.set_alpha(.7)
        a1.set_yscale("log"); a1.axhline(hard_body, color="r", ls="--", lw=1, label=f"hard-body radius ({hard_body:g} m)")
        a1.set_ylabel("Realised miss distance [m] (log)"); a1.set_title("Miss-distance distribution (per threat)")
        a1.tick_params(axis="x", rotation=30); a1.legend(fontsize=8)
        for d, n, c in zip(data, names, PALETTE):
            s = np.sort(d); a2.step(s, np.arange(1, s.size + 1) / s.size, where="post", color=c, label=f"{n} (n={s.size})")
        a2.set_xscale("log"); a2.axvline(hard_body, color="r", ls="--", lw=1)
        a2.set_xlabel("Miss distance [m] (log)"); a2.set_ylabel("Empirical CDF"); a2.set_title("Miss-distance ECDF")
        a2.legend(fontsize=7)
    _footer(fig, res, "Distribution pools all threats whose closest approach occurred in the test episodes.")
    fig.subplots_adjust(bottom=0.25)
    return _save(fig, outdir, "04_miss_distance_distribution.png")


def plot_unnecessary(res, outdir):
    return _bar(res, outdir, "05_unnecessary_maneuver_rate.png", "Unnecessary-manoeuvre rate",
                "unnecessary burns / all burns [%]", lambda m: 100 * m["unnecessary_maneuver_rate"]["value"],
                lambda m: tuple(100 * c for c in m["unnecessary_maneuver_rate"]["ci95"]), "{:.1f}%", (0, 105),
                "n/a = agent never burned. Justified iff true coasting miss < risk_miss (see config).")


def plot_pulses(res, outdir):
    return _bar(res, outdir, "06_sensing_pulses.png", "Sensing pulses per episode", "pulses / episode",
                lambda m: m["pulses"]["per_episode"]["mean"], lambda m: m["pulses"]["ci95_mean"], "{:.1f}")


def plot_reward_components(res, outdir):
    names = [n for n in _avail(res) if res[n].metrics.get("reward_components_mean_per_episode")]
    fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(names) + 3), 4.8))
    colors = dict(zip(COMP_ORDER, PALETTE))
    x = np.arange(len(names))
    pos = np.zeros(len(names)); neg = np.zeros(len(names))
    for c in COMP_ORDER:
        v = np.array([res[n].metrics["reward_components_mean_per_episode"].get(c, 0.0) for n in names])
        base = np.where(v >= 0, pos, neg)
        ax.bar(x, v, bottom=base, color=colors[c], label=c, edgecolor="k", linewidth=.3)
        pos += np.where(v >= 0, v, 0); neg += np.where(v < 0, v, 0)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right")
    ax.axhline(0, color="k", lw=.8); ax.set_ylabel("Mean reward contribution per episode")
    ax.set_title("Reward components by agent (evaluation episodes, full reward)")
    ax.legend(ncol=3, fontsize=8)
    _footer(fig, res)
    fig.subplots_adjust(bottom=0.28)
    return _save(fig, outdir, "07_reward_components.png")


def plot_ablation(abl: Mapping[str, Sequence[AgentResult]], outdir: str, note: str = "", title: Optional[str] = None) -> str:
    """abl: variant -> list of AgentResult (one per training seed).  Bars = mean over training seeds, dots = each seed."""
    variants = list(abl)
    specs = [("Survival rate [%]", lambda m: 100 * m["survival_rate"]["value"]),
             ("Collisions / 1,000 threats", lambda m: m["collisions_per_1000_threats"]["value"]),
             ("Delta-v / episode [m/s]", lambda m: m["total_dv"]["per_episode"]["mean"]),
             ("Unnecessary-manoeuvre rate [%]", lambda m: 100 * m["unnecessary_maneuver_rate"]["value"]),
             ("Pulses / episode", lambda m: m["pulses"]["per_episode"]["mean"])]
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.4))
    for ax, (title, g) in zip(axes, specs):
        for i, v in enumerate(variants):
            vals = np.array([g(r.metrics) for r in abl[v] if r.available], float)
            if not vals.size:
                continue
            ax.bar(i, np.nanmean(vals), color=PALETTE[i % 10], edgecolor="k", linewidth=.5, alpha=.8)
            ax.scatter(np.full(vals.size, i), vals, color="k", s=14, zorder=3)
        ax.set_xticks(range(len(variants))); ax.set_xticklabels(variants, rotation=40, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9)
    fig.suptitle(title or "Reward ablation (ES-trained stand-in policies, mock environment; bars = mean over training seeds, dots = seeds)", fontsize=10)
    if note:
        fig.text(0.01, 0.0, note, fontsize=7, color="#555")
    fig.subplots_adjust(bottom=0.3, top=0.85)
    return _save(fig, outdir, "08_ablation_comparison.png")


def make_all(res: Mapping[str, AgentResult], outdir: str, hard_body: float = 15.0) -> List[str]:
    return [plot_survival(res, outdir), plot_collisions(res, outdir), plot_dv(res, outdir),
            plot_miss(res, outdir, hard_body), plot_unnecessary(res, outdir), plot_pulses(res, outdir),
            plot_reward_components(res, outdir)]
