"""How good is a policy that never looks at a threat? (Member 4)

Fires a fixed-direction burn of size b (x 1 m/s) every step and reports survival and total dv.
If this "blind" policy survives as often as a trained agent, the agent may have learned the same
trick instead of dodging. Compare its numbers with the trained agent's evaluation.

  python -m training.probe_blind_burn --config configs/easy.yaml
"""
from __future__ import annotations

import argparse

import numpy as np

from training.components import build_env, find_member3


def run(config, b, episodes, comps):
    env = build_env(config, comps)
    rng = np.random.default_rng(0)
    hits, dv = 0, 0.0
    for ep in range(episodes):
        env.reset(seed=100 + ep)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        done = False
        while not done:
            _, _, term, trunc, info = env.step(np.r_[d * b, 1.0])
            done = term or trunc
        hits += info["collision"]
        dv += env.dv_used
    return 1 - hits / episodes, dv / episodes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/easy.yaml")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--burns", nargs="+", type=float, default=[0.0, 0.03, 0.1, 0.3])
    args = ap.parse_args(argv)
    path = find_member3()
    comps = dict(reward="member3", extra_path=[path] if path else [])
    for b in args.burns:
        s, dv = run(args.config, b, args.episodes, comps)
        print(f"burn {b:<5} m/s/step: survival {s:.2f}   dv/episode {dv:6.1f} m/s")


if __name__ == "__main__":
    main()
