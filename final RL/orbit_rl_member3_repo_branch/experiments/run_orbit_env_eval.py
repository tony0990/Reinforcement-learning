"""Evaluate all agents on Member 1's OrbitEnv (run from the repo root).

    python -m experiments.run_orbit_env_eval --episodes 200 --out results/member3/orbit_eval \\
        [--config configs/default.yaml] [--ppo ckpt] [--recurrent_ppo ckpt] [--sac ckpt] [--dqn ckpt] [--extra-npy model.npy]
"""
from __future__ import annotations

import argparse, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from eval import evaluate_many, export, plots
from experiments.es_trainer import ESPolicyAgent, N_PIC_FEAT, picture_features
from experiments.orbit_env_setup import (TEST_SEEDS_START, base_reward_config, criterion, default_registry,
                                         make_env_factory, parse_obs)
from env.orbit_env import load_config


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--out", default="results/member3/orbit_eval")
    ap.add_argument("--config", default=None, help="OrbitEnv YAML (overrides on top of configs/default.yaml)")
    ap.add_argument("--seed-start", type=int, default=TEST_SEEDS_START)
    ap.add_argument("--shield", action="store_true", help="Enable Member 2's action shield for all agents")
    for k in ("ppo", "recurrent_ppo", "sac", "dqn"):
        ap.add_argument(f"--{k}", default="")
    ap.add_argument("--extra-npy", default="", help="ES stand-in policy parameters (NOT PPO)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    rcfg, crit = base_reward_config(a.config), criterion()
    ef = make_env_factory(a.config, rcfg, shield_enabled=a.shield)
    ck = {k: getattr(a, k) for k in ("ppo", "recurrent_ppo", "sac", "dqn")}
    reg = default_registry(a.config, ck)
    if a.extra_npy:
        th = np.load(a.extra_npy)
        fn = lambda obs: picture_features(parse_obs(obs, cfg), float(obs[6]), 50.0)
        reg["es_policy_standin"] = lambda: ESPolicyAgent(th, "es_policy_standin", fn, 1.0)
    seeds = list(range(a.seed_start, a.seed_start + a.episodes))
    res = evaluate_many(ef, reg, seeds, crit)
    conf = dict(env="Member2Env + Member3 OrbitReward + full-covariance predictor", shield=a.shield,
                env_config=cfg, reward=rcfg.to_dict(),
                unnecessary_criterion=crit.__dict__, test_seeds=[seeds[0], seeds[-1]], n_episodes=a.episodes,
                agents=list(reg), checkpoints=ck)
    paths = export.save_all(res, a.out, conf)
    plots.make_all(res, os.path.join(a.out, "plots"), cfg["sat_radius_m"])
    for r in export.summary_rows(res):
        print(r)
    print("saved:", paths)


if __name__ == "__main__":
    main()
