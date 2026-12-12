"""Reward ablation: train one policy per reward variant (and training seed), evaluate all with the SAME
protocol (full reward env, identical fixed test seeds), then aggregate.

    python -m experiments.ablation train --variant full --seed 0 --iters 60
    python -m experiments.ablation report

Variants: full, no_fuel, no_close_approach, no_station_keeping, no_sensing.
Training reward = variant reward.  Evaluation env always uses the FULL reward so that reward components are
comparable; the six evaluation metrics do not depend on the reward at all.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import UnnecessaryCriterion, evaluate_agent, export, plots
from experiments.common import TEST_SEEDS_START, make_env_factory
from experiments.es_trainer import ESConfig, ESPolicyAgent, ESTrainer
from orbit_mock import MockConfig
from rewards import ABLATION_VARIANTS, RewardConfig
from rewards.config import variant_config

OUT = "results/ablation"
N_TEST = 100
ENV_CONFIG = MockConfig().to_dict()      # overridden by ablation_orbit_env.py
PLOT_TITLE = None


def train_one(variant: str, seed: int, iters: int) -> None:
    base, mcfg = RewardConfig(), MockConfig()
    es_cfg = ESConfig(iterations=iters)
    t0 = time.time()
    trainer = ESTrainer(es_cfg)
    agent = trainer.train(make_env_factory(variant_config(base, variant), mcfg), seed)     # training env: variant reward
    seeds = list(range(TEST_SEEDS_START, TEST_SEEDS_START + N_TEST))
    name = f"{variant}_s{seed}"
    res = evaluate_agent(make_env_factory(base, mcfg), lambda: ESPolicyAgent(agent.theta, name), name, seeds,
                         UnnecessaryCriterion())                                           # eval env: full reward, fresh
    os.makedirs(f"{OUT}/runs", exist_ok=True); os.makedirs(f"{OUT}/models", exist_ok=True)
    np.save(f"{OUT}/models/{name}.npy", agent.theta)
    with open(f"{OUT}/runs/{name}.pkl", "wb") as f:
        pickle.dump(dict(result=res, history=trainer.history, es_config=es_cfg.__dict__,
                         reward_config=variant_config(base, variant).to_dict(), train_seconds=time.time() - t0), f)
    m = res.metrics
    print(f"{name}: survival={m['survival_rate']['value']:.2f} coll/1000={m['collisions_per_1000_threats']['value']:.1f} "
          f"dv/ep={m['total_dv']['per_episode']['mean']:.2f} unn={m['unnecessary_maneuver_rate']['value']:.2f} "
          f"pulses/ep={m['pulses']['per_episode']['mean']:.1f} ({time.time()-t0:.0f}s)")


def report() -> None:
    runs = {}
    for fn in sorted(os.listdir(f"{OUT}/runs")):
        with open(f"{OUT}/runs/{fn}", "rb") as f:
            d = pickle.load(f)
        v = fn.rsplit("_s", 1)[0]
        runs.setdefault(v, []).append(d)
    abl = {v: [d["result"] for d in runs[v]] for v in ABLATION_VARIANTS if v in runs}
    rows = []
    for v, lst in abl.items():
        g = lambda f: np.array([f(r.metrics) for r in lst], float)
        stat = lambda x: f"{np.nanmean(x):.3g} ± {np.nanstd(x, ddof=1) if len(x) > 1 else 0:.2g}"
        rows.append({"variant": v, "training_seeds": len(lst),
                     "survival_%": stat(100 * g(lambda m: m["survival_rate"]["value"])),
                     "collisions_per_1000": stat(g(lambda m: m["collisions_per_1000_threats"]["value"])),
                     "dv_per_episode": stat(g(lambda m: m["total_dv"]["per_episode"]["mean"])),
                     "unnecessary_%": stat(100 * g(lambda m: m["unnecessary_maneuver_rate"]["value"])),
                     "maneuvers_per_ep": stat(g(lambda m: m["unnecessary_maneuver_rate"]["maneuvers"] / m["n_episodes"])),
                     "pulses_per_episode": stat(g(lambda m: m["pulses"]["per_episode"]["mean"])),
                     "median_miss_m": stat(g(lambda m: m["miss_distance"]["median"]))})
    export.save_table(rows, f"{OUT}/ablation_table.csv", f"{OUT}/ablation_table.md")
    per_run = [{"run": r.name, **{k: v for k, v in export.summary_rows({r.name: r})[0].items()}} for lst in abl.values() for r in lst]
    export.save_table(per_run, f"{OUT}/ablation_per_run.csv", f"{OUT}/ablation_per_run.md")
    export.save_json({"variants": {v: runs[v][0]["reward_config"] for v in runs}, "es_config": runs[next(iter(runs))][0]["es_config"],
                      "env_config": ENV_CONFIG, "n_test_episodes": N_TEST, "test_seed_start": TEST_SEEDS_START,
                      "training_histories": {f"{v}_s{i}": d["history"] for v, l in runs.items() for i, d in enumerate(l)}},
                     f"{OUT}/ablation_config.json")
    plots.plot_ablation(abl, f"{OUT}/plots", "ES-trained stand-in policies; not PPO.", title=PLOT_TITLE)
    print(open(f"{OUT}/ablation_table.md").read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--variant", required=True, choices=ABLATION_VARIANTS)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--iters", type=int, default=60)
    sub.add_parser("report")
    a = ap.parse_args()
    train_one(a.variant, a.seed, a.iters) if a.cmd == "train" else report()
