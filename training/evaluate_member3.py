"""Run Member 3's evaluation suite with Member 4's trained agents (Member 4).

Member 3's own --ppo / --recurrent_ppo flags feed the model the RAW observation, but these models
were trained on normalised (and augmented) observations. This script loads them with load_agent(),
and uses Member 3's runner, metrics, tables and plots unchanged.

  python -m training.evaluate_member3 --run ppo_curr=runs/ppo_curr --run ppo_nocurr=runs/ppo_nocurr \\
         --run rppo_curr=runs/rppo_curr --episodes 200

Needs Member 3's code: the folder orbit_rl_member3_repo_branch/, or their git branch
(`git fetch origin`), or --member3-dir PATH.
"""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

SUB = "orbit_rl_member3_repo_branch"


def locate_member3(explicit=None) -> str:
    """Folder that holds Member 3's eval/, experiments/, baselines/ and rewards/."""
    for d in ([explicit] if explicit else [SUB]):
        if os.path.isdir(os.path.join(d, "eval")):
            return os.path.abspath(d)
    if not explicit:
        for ref in ("origin/feature/member-3", "feature/member-3"):
            res = subprocess.run(["git", "archive", ref, SUB], capture_output=True)
            if res.returncode == 0:
                tmp = tempfile.mkdtemp(prefix="m3_eval_")
                with tarfile.open(fileobj=io.BytesIO(res.stdout)) as tar:
                    tar.extractall(tmp)
                return os.path.join(tmp, SUB)
    raise SystemExit("Member 3's code not found: run `git fetch origin` or pass --member3-dir")


class Member4Agent:
    """Member 3's agent interface: reset(seed), act(obs, info) -> action."""

    def __init__(self, loaded):
        self.loaded, self.name = loaded, "member4"
        self.reset()

    def reset(self, seed=None):
        self.state, self.start = None, np.ones((1,), dtype=bool)

    def act(self, obs, info=None):
        action, self.state = self.loaded.act(obs, state=self.state, episode_start=self.start)
        self.start = np.zeros((1,), dtype=bool)
        return action


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=DIR", help="repeatable")
    ap.add_argument("--which", choices=["final", "best"], default="best")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--config", default=None, help="OrbitEnv YAML (default: configs/default.yaml)")
    ap.add_argument("--out", default="results/member4_eval")
    ap.add_argument("--member3-dir", default=None)
    args = ap.parse_args(argv)

    sys.path.insert(0, locate_member3(args.member3_dir))     # must come before `rewards` is imported
    from env.orbit_env import load_config
    from eval import evaluate_many, export, plots
    from experiments.orbit_env_setup import (TEST_SEEDS_START, base_reward_config, criterion,
                                             default_registry, make_env_factory)
    from training.loading import load_agent

    cfg, rcfg, crit = load_config(args.config), base_reward_config(args.config), criterion()
    registry = default_registry(args.config, {})
    for unused in ("ppo", "recurrent_ppo", "sac", "dqn"):    # other checkpoints are not evaluated here
        registry.pop(unused, None)
    runs = dict(r.split("=", 1) for r in args.run)
    for name, path in runs.items():
        registry[name] = lambda p=path: Member4Agent(load_agent(p, args.which))

    seeds = list(range(TEST_SEEDS_START, TEST_SEEDS_START + args.episodes))
    res = evaluate_many(make_env_factory(args.config, rcfg), registry, seeds, crit)
    conf = dict(env="OrbitEnv", env_config=cfg, reward=rcfg.to_dict(), unnecessary_criterion=crit.__dict__,
                test_seeds=[seeds[0], seeds[-1]], n_episodes=args.episodes, agents=list(registry),
                checkpoints=runs, which=args.which)
    paths = export.save_all(res, args.out, conf)
    plots.make_all(res, os.path.join(args.out, "plots"), cfg["sat_radius_m"])
    for row in export.summary_rows(res):
        print(row)
    print("saved:", paths)


if __name__ == "__main__":
    main()
