"""Why does a run score 0 at the end? (Member 4)

Evaluates the saved "best" and "final" models twice each: deterministic (the policy's mean action,
what the learning curves use) and stochastic (mean + exploration noise, what training used).
If "final" survives stochastically but not deterministically, the noise was doing the dodging.

  python -m training.diagnose runs/ppo_easy_200k_v2
"""
from __future__ import annotations

import argparse

from training.evaluation import evaluate
from training.loading import load_agent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--episodes", type=int, default=100)
    args = ap.parse_args(argv)
    for which in ("best", "final"):
        agent = load_agent(args.run, which)
        for deterministic in (True, False):
            r = evaluate(agent.model, agent.env, args.episodes, seed=1000, deterministic=deterministic)
            mode = "deterministic" if deterministic else "stochastic"
            print(f"{which:5s} {mode:13s}  survival {r['survival_rate']:.2f}  dv {r['mean_dv']:6.1f} m/s  "
                  f"pulses {r['mean_pulses']:.0f}")
        std = agent.model.policy.log_std.exp().detach().cpu().numpy()
        print(f"{which:5s} exploration std per action: {std.round(2)}")


if __name__ == "__main__":
    main()
