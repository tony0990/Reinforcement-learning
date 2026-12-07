"""CLI: evaluate all registered agents on fixed test seeds.

    python -m eval.run_evaluation --episodes 200 --out results/eval \
        [--ppo path --recurrent_ppo path --sac path --dqn path] [--extra-npy results/ablation/models/full_s0.npy]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import UnnecessaryCriterion, evaluate_many
from eval import export, plots
from experiments.common import TEST_SEEDS_START, default_registry, make_env_factory
from experiments.es_trainer import ESPolicyAgent
from orbit_mock import MockConfig
from rewards import RewardConfig


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--seed-start", type=int, default=TEST_SEEDS_START)
    for k in ("ppo", "recurrent_ppo", "sac", "dqn"):
        ap.add_argument(f"--{k}", default="", help=f"checkpoint path for {k}")
    ap.add_argument("--extra-npy", default="", help="ES-policy parameter file to include as 'es_policy'")
    a = ap.parse_args(argv)

    rcfg, mcfg, crit = RewardConfig(), MockConfig(), UnnecessaryCriterion()
    env_factory = make_env_factory(rcfg, mcfg)
    probe = env_factory()
    ck = {k: getattr(a, k) for k in ("ppo", "recurrent_ppo", "sac", "dqn")}
    reg = default_registry(probe, ck)
    if a.extra_npy:
        th = np.load(a.extra_npy)
        reg["es_policy_standin"] = lambda: ESPolicyAgent(th, "es_policy_standin")
    seeds = list(range(a.seed_start, a.seed_start + a.episodes))
    res = evaluate_many(env_factory, reg, seeds, crit)
    cfg = dict(env="orbit_mock (STAND-IN, not Member 1's OrbitEnv)", mock_config=mcfg.to_dict(), reward=rcfg.to_dict(),
               unnecessary_criterion=crit.__dict__, test_seeds=[seeds[0], seeds[-1]], n_episodes=a.episodes,
               agents=list(reg), checkpoints=ck)
    paths = export.save_all(res, a.out, cfg)
    plots.make_all(res, os.path.join(a.out, "plots"), mcfg.hard_body_radius)
    for r in export.summary_rows(res):
        print(r)
    print("saved:", paths)


if __name__ == "__main__":
    main()
