"""Learning-curve figures for the report (Member 4).

  python -m training.plot_curves runs/ppo_curr runs/ppo_nocurr runs/rppo_curr --out figs

Produces:
  eval_survival.png / eval_return.png   fixed-seed evaluation on the target config (fair comparison)
  train_survival.png                    survival during training (curriculum stages are shaded)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_monitor(run: Path) -> pd.DataFrame:
    frames = [pd.read_csv(f, skiprows=1) for f in sorted((run / "monitor").glob("*.monitor.csv"))]
    df = pd.concat(frames).sort_values("t").reset_index(drop=True)
    df["timesteps"] = df["l"].cumsum()
    df["survived"] = 1.0 - df["collision"].astype(str).str.lower().isin(["true", "1", "1.0"]).astype(float)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--smooth", type=int, default=100, help="episodes in the training-curve moving average")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path(r) for r in args.runs]

    for col, title, fn in [("survival_rate", "Survival rate on target config", "eval_survival.png"),
                           ("mean_return", "Mean return on target config", "eval_return.png")]:
        plt.figure(figsize=(7, 4))
        for r in runs:
            if (r / "eval_log.csv").exists():
                d = pd.read_csv(r / "eval_log.csv")
                plt.plot(d["timesteps"], d[col], marker="o", ms=3, label=r.name)
        plt.xlabel("timesteps"); plt.ylabel(col); plt.title(title); plt.grid(alpha=.3); plt.legend()
        plt.tight_layout(); plt.savefig(out / fn, dpi=150); plt.close()

    plt.figure(figsize=(7, 4))
    for r in runs:
        if not (r / "monitor").exists():
            continue
        d = load_monitor(r)
        line, = plt.plot(d["timesteps"], d["survived"].rolling(args.smooth, min_periods=10).mean(), label=r.name)
        if "stage" in d and d["stage"].nunique() > 1:         # mark where each stage began
            for s, first in d.groupby("stage")["timesteps"].min().items():
                if s > 0:
                    plt.axvline(first, color=line.get_color(), ls=":", alpha=.5)
    plt.xlabel("timesteps"); plt.ylabel("survival (training distribution)")
    plt.title("Training survival (dotted = next curriculum stage)"); plt.grid(alpha=.3); plt.legend()
    plt.tight_layout(); plt.savefig(out / "train_survival.png", dpi=150); plt.close()
    print("figures in", out)


if __name__ == "__main__":
    main()
