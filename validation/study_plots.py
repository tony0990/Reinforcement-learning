"""Plot the saved submission study without rerunning experiments."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    source = Path(__file__).resolve().parents[1] / "results/member2/submission_study"
    metrics = json.loads((source / "metrics.json").read_text())
    scenarios = ["easy", "default", "attack"]
    variants = ["coast_sensing", "shield", "rule_industry", "rule_conservative", "rule_industry_shield", "shield_perfect_detection"]
    labels = ["Coasting + sensing", "Shield", "Rule 1e-4", "Rule 1e-5", "Rule + shield", "Oracle detection + shield"]
    colors = ["#91a2b4", "#087f8c", "#c66a32", "#e6a46c", "#142b45", "#6b67a8"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True, constrained_layout=True)
    for ax, scenario in zip(axes, scenarios):
        values = [100*metrics[scenario][v]["survival_rate"]["value"] for v in variants]
        cis = [metrics[scenario][v]["survival_rate"]["ci95"] for v in variants]
        errors = np.array([[val-100*ci[0] for val, ci in zip(values, cis)],
                           [100*ci[1]-val for val, ci in zip(values, cis)]])
        ax.bar(np.arange(6), values, color=colors, yerr=np.maximum(errors, 0), capsize=3)
        ax.set(title=scenario.title(), ylim=(0, 115), xticks=np.arange(6),
               xticklabels=["Coast", "Shield", "Rule\n1e-4", "Rule\n1e-5", "Rule +\nshield", "Oracle"])
        for i, value in enumerate(values):
            ax.text(i, max(value+2, 3), f"{value:.0f}%", ha="center", va="bottom", fontsize=9)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Episodes reaching full horizon (%)")
    fig.suptitle("Member 2 submission study: 20 test episodes per case, 95% Wilson intervals", fontsize=13)
    fig.savefig(source / "survival.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    x=np.arange(3)
    for i, (variant, label, color) in enumerate(zip(variants[1:5], labels[1:5], colors[1:5])):
        offset=(i-1.5)*.18
        axes[0].bar(x+offset,[metrics[s][variant]["total_dv"]["per_episode"]["mean"] for s in scenarios],width=.18,label=label,color=color)
        axes[1].bar(x+offset,[metrics[s][variant]["sensor_energy_j"]["mean"] for s in scenarios],width=.18,label=label,color=color)
    axes[0].set(title="Mean delta-v", ylabel="m/s per observed episode")
    axes[1].set(title="Mean sensor energy", ylabel="J per observed episode")
    for ax in axes:
        ax.set_xticks(x, [s.title() for s in scenarios]); ax.grid(axis="y",alpha=.2)
    axes[1].legend(fontsize=8)
    fig.suptitle("Cost totals are censored by early collisions and are not efficiency rankings",fontsize=12)
    fig.savefig(source / "costs.png",dpi=160)
    plt.close(fig)
    print(f"Saved study plots in {source}")


if __name__ == "__main__": main()
