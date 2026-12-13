"""Fuel-penalty experiment (Member 4): same training, different w_fuel, several seeds.

  python -m training.fuel_sweep --weights 0.3 0.5 1.0 3.0 --seeds 0 1 2 --timesteps 300000
  python -m training.fuel_sweep --summarize-only          # tables + figure from what is already done

* Resumable: a finished run has runs/fuel_sweep/<name>/result.json and is skipped, so you can stop
  and restart, or use --max-runs N to do a few at a time.
* Every run is scored AFTER training by the SAME reference reward (Member 3's untouched OrbitEnv
  preset) on the same fixed episodes (seed 1000). Survival, dv and fuel do not depend on the reward
  at all, and the return is only comparable between runs because it uses one reference reward
  (the return each run optimised has a different scale for different w_fuel).
* All numbers are per EPISODE: dv_total is the sum over every step of the episode.
Weights: 0.3 is Member 3's preset (the "original" value); the others are what we test against it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS = ["survival_rate", "collision_rate", "mean_dv", "mean_fuel_left_kg", "mean_return"]


def run_name(algo, w, seed):
    return f"{algo}_fuel{w}_s{seed}"


def train_and_score(args, algo, w, seed):
    from training.evaluation import evaluate
    from training.loading import components_from_args, load_agent
    from training.train import main as train_main

    run = Path(args.out) / run_name(algo, w, seed)
    train_main(["--algo", algo, "--config", args.config, "--eval-config", args.config, "--no-curriculum",
                "--total-timesteps", str(args.timesteps), "--n-envs", str(args.n_envs), "--seed", str(seed),
                "--eval-freq", str(max(args.timesteps // 4, 1)), "--eval-episodes", "20",
                "--reward", "member3", "--reward-kwargs", json.dumps({"w_fuel": w}),
                "--out", args.out, "--run-name", run.name, "--device", args.device])
    saved = json.loads((run / "args.json").read_text())
    ref = {**components_from_args(saved), "reward_kwargs": {}}       # reference reward = the untouched preset
    agent = load_agent(run, "final", components=ref)
    res = evaluate(agent.model, agent.env, n_episodes=args.eval_episodes, seed=1000)
    res.update(algo=algo, w_fuel=w, seed=seed, timesteps=args.timesteps, config=args.config)
    (run / "result.json").write_text(json.dumps(res, indent=2))
    print(f"[done] {run.name}: survival {res['survival_rate']:.2f}  dv {res['mean_dv']:.1f}  "
          f"fuel left {res['mean_fuel_left_kg']:.2f} kg  ref-return {res['mean_return']:.1f}")


def summarize(out, fig_dir="figs"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    rows = [json.loads(p.read_text()) for p in sorted(Path(out).glob("*/result.json"))]
    if not rows:
        print("no finished runs in", out)
        return
    df = pd.DataFrame(rows)
    g = df.groupby(["algo", "w_fuel"])
    mean, std, n = g[METRICS].mean(), g[METRICS].std(ddof=1).fillna(0.0), g.size()
    table = mean.copy()
    for m in METRICS:
        table[m] = [f"{a:.2f} ± {b:.2f}" if m != "mean_return" else f"{a:.1f} ± {b:.1f}"
                    for a, b in zip(mean[m], std[m])]
    table.insert(0, "seeds", n)
    Path(out).mkdir(parents=True, exist_ok=True)
    df.sort_values(["algo", "w_fuel", "seed"]).to_csv(Path(out) / "all_runs.csv", index=False)
    table.to_csv(Path(out) / "summary.csv")
    try:
        md = table.reset_index().to_markdown(index=False)       # needs the optional `tabulate` package
    except ImportError:
        md = table.to_string()
    (Path(out) / "summary.md").write_text(md + "\n")
    print(table.to_string())

    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    titles = {"survival_rate": "survival rate", "mean_dv": "total dv per episode (m/s)",
              "mean_fuel_left_kg": "fuel left (kg)", "mean_return": "return (reference reward)"}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, m in zip(axes, titles):
        for k, (algo, sub) in enumerate(df.groupby("algo")):
            ws = sorted(sub["w_fuel"].unique())
            xs = [i + 0.2 * k for i in range(len(ws))]
            ax.bar(xs, [mean.loc[(algo, w), m] for w in ws], 0.18, yerr=[std.loc[(algo, w), m] for w in ws],
                   capsize=3, label=algo, alpha=.8)
            for x, w in zip(xs, ws):
                ax.scatter([x] * len(sub[sub.w_fuel == w]), sub[sub.w_fuel == w][m], c="k", s=8, zorder=3)
        ax.set_xticks(range(len(ws))); ax.set_xticklabels(ws); ax.set_xlabel("w_fuel"); ax.set_title(titles[m])
    axes[0].legend(); plt.tight_layout(); plt.savefig(Path(fig_dir) / "fuel_sweep.png", dpi=150); plt.close()
    print("figure:", Path(fig_dir) / "fuel_sweep.png")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", nargs="+", choices=["ppo", "rppo"], default=["ppo"])
    ap.add_argument("--weights", nargs="+", type=float, default=[0.3, 0.5, 1.0, 3.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--timesteps", type=int, default=300_000)
    ap.add_argument("--config", default="configs/easy.yaml")
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/fuel_sweep")
    ap.add_argument("--max-runs", type=int, default=None, help="stop after this many NEW runs")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.summarize_only:
        done = 0
        for algo in args.algo:
            for seed in args.seeds:
                for w in args.weights:
                    if (Path(args.out) / run_name(algo, w, seed) / "result.json").exists():
                        continue
                    if args.max_runs is not None and done >= args.max_runs:
                        break
                    train_and_score(args, algo, w, seed)
                    done += 1
    summarize(args.out)


if __name__ == "__main__":
    main()
