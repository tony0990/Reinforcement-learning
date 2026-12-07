"""Reward ablation on Member 1's real OrbitEnv (run from the repo root).

    python -m experiments.ablation_orbit_env train --variant full --seed 0 --iters 60
    python -m experiments.ablation_orbit_env report

Same protocol as experiments/ablation.py: train under the variant reward, evaluate with the FULL reward on fixed
test seeds.  Learner = ES linear policy (stand-in for PPO)."""
from __future__ import annotations

import argparse, os, pickle, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import evaluate_agent
from experiments import ablation as abl
from experiments.es_trainer import ESConfig, ESPolicyAgent, ESTrainer, N_PIC_FEAT, picture_features
from experiments.orbit_env_setup import (TEST_SEEDS_START, base_reward_config, criterion, make_env_factory, parse_obs)
from env.orbit_env import load_config
from rewards import ABLATION_VARIANTS
from rewards.config import variant_config

abl.OUT = "results/member3/orbit_ablation"
abl.N_TEST = 100
abl.ENV_CONFIG = load_config()
abl.PLOT_TITLE = "Reward ablation on OrbitEnv (ES-trained stand-in policies; bars = mean over training seeds, dots = seeds)"
THRUST = 1.0     # action in [-1,1] scaled by max_dv_per_step (1 m/s): dodging needs ~2-3 m/s within the 10 s warning


def feature_fn():
    cfg = load_config()
    return lambda obs: picture_features(parse_obs(obs, cfg), float(obs[6]), miss_scale=50.0)


def train_one(variant: str, seed: int, iters: int) -> None:
    base = base_reward_config()
    es_cfg = ESConfig(iterations=iters, episodes_per_eval=2, sigma=0.1, lr=0.1)
    t0 = time.time()
    trainer = ESTrainer(es_cfg, feature_fn=feature_fn(), thrust_scale=THRUST, n_features=N_PIC_FEAT)
    agent = trainer.train(make_env_factory(None, variant_config(base, variant)), seed)
    seeds = list(range(TEST_SEEDS_START, TEST_SEEDS_START + abl.N_TEST))
    name = f"{variant}_s{seed}"
    res = evaluate_agent(make_env_factory(None, base),
                         lambda: ESPolicyAgent(agent.theta, name, feature_fn(), THRUST), name, seeds, criterion())
    os.makedirs(f"{abl.OUT}/runs", exist_ok=True); os.makedirs(f"{abl.OUT}/models", exist_ok=True)
    np.save(f"{abl.OUT}/models/{name}.npy", agent.theta)
    with open(f"{abl.OUT}/runs/{name}.pkl", "wb") as f:
        pickle.dump(dict(result=res, history=trainer.history, es_config=es_cfg.__dict__,
                         reward_config=variant_config(base, variant).to_dict(), train_seconds=time.time() - t0), f)
    m = res.metrics
    print(f"{name}: survival={m['survival_rate']['value']:.2f} coll/1000={m['collisions_per_1000_threats']['value']:.1f} "
          f"dv/ep={m['total_dv']['per_episode']['mean']:.1f} unn={m['unnecessary_maneuver_rate']['value']:.2f} "
          f"pulses/ep={m['pulses']['per_episode']['mean']:.0f} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--variant", required=True, choices=ABLATION_VARIANTS)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--iters", type=int, default=60)
    sub.add_parser("report")
    a = ap.parse_args()
    train_one(a.variant, a.seed, a.iters) if a.cmd == "train" else abl.report()
