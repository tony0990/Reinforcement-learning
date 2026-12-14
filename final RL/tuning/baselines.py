"""Reference agents on the same test seeds the sweep uses, so DQN / SAC results have something to beat.

python -m tuning.baselines                 # random agent and "never manoeuvre" agent
"""
import argparse

import numpy as np

from agents.common import make_orbit_env
from tuning.sweep import TEST_SEEDS


def run(config, policy, reward="default"):
    env = make_orbit_env(config, reward)
    rets, hits, dvs = [], 0, []
    for s in TEST_SEEDS:
        obs, _ = env.reset(seed=s)
        env.action_space.seed(s)
        done, total, dv = False, 0.0, 0.0
        while not done:
            obs, r, term, trunc, info = env.step(policy(env))
            total, dv, done = total + r, dv + info["dv"], term or trunc
        rets.append(total)
        dvs.append(dv)
        hits += bool(info["collision"])
    return np.mean(rets), hits / len(rets), np.mean(dvs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/easy.yaml")
    ap.add_argument("--reward", choices=["default", "v1"], default="default")
    args = ap.parse_args()
    agents = {"random": lambda env: env.action_space.sample(),
              "idle (never manoeuvre, no pulse)": lambda env: np.array([0, 0, 0, -1.0])}
    print(f"{'agent':36s} mean_return  collision_rate  mean_dv")
    for name, pol in agents.items():
        ret, coll, dv = run(args.config, pol, args.reward)
        print(f"{name:36s} {ret:11.2f}  {coll:14.2f}  {dv:7.2f}")