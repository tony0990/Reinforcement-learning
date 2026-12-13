"""One environment recipe for every agent, so the comparison between techniques is fair.

Member 1 env (physics, threats) + Member 2 radar sensor and Kalman tracker + Member 3 reward,
then the Member 4/5 wrappers: burn gate (no thrust without a tracked danger, which stops the
"blind dodge" shortcut), readable miss features, and a sensing pulse every PULSE_EVERY seconds.

    kind="continuous"  action = dv (3,) in [-1, 1]          PPO, A2C, SAC, Recurrent PPO, MARL
    kind="discrete"    action = Discrete(20) burn table      DQN, Q-learning, SARSA
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
M3 = ROOT / "orbit_rl_member3_repo_branch"
if str(M3) not in sys.path:
    sys.path.append(str(M3))        # Member 3's `rewards` package (appended: never shadows our own modules)

import numpy as np                                           # noqa: E402

from env.orbit_env import load_config                        # noqa: E402
from member2 import Member2Env                               # noqa: E402
from wrappers.auto_pulse import AutoPulse                    # noqa: E402
from wrappers.burn_gate import BurnGate                      # noqa: E402
from wrappers.discrete_actions import DiscreteActions        # noqa: E402
from wrappers.miss_features import MissFeatures              # noqa: E402

FLEET_CONFIG = str(ROOT / "configs" / "fleet.yaml")
PULSE_EVERY = 3          # seconds between sensing pulses (the "wave")
SAT_ID0 = 950 * 10_000_000   # ids of satellites seen as obstacles (fleet teammates, crossing satellites)


class ConjunctionGenerator:
    """Member 1's threat generator plus, now and then, another satellite on a crossing orbit.

    In the fleet every satellite flies its own orbital plane; two planes cross at the line of
    nodes, where a pair of satellites can arrive together and meet at 2v sin(angle/2), i.e. a few
    km/s (fleet/world.py). Single agents train alone, so this adds the same encounter to their
    training: a 5 m satellite closing at 1-11 km/s, usually on a collision course."""

    def __init__(self, inner, cfg, rate=0.004, speed=(1.0, 11.0), attack=0.75):
        self.inner, self.cfg = inner, cfg
        self.rate, self.speed, self.attack = rate, speed, attack
        self._next = SAT_ID0 + 5_000_000

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def reset(self, *a, **k):
        return self.inner.reset(*a, **k) if hasattr(self.inner, "reset") else None

    def spawn(self, t, rng, sat=None):
        out = self.inner.spawn(t, rng, sat)
        if rng.random() < self.rate:
            from env.interfaces import Threat
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            speed = rng.uniform(*self.speed) * 1e3
            warn = float(self.cfg["threats"]["warning_time_s"]) * rng.uniform(1.0, 1.5)
            attack = rng.random() < self.attack
            miss = rng.uniform(0, 3) if attack else abs(rng.normal(0, 60))
            perp = np.cross(u, rng.normal(size=3))
            perp /= np.linalg.norm(perp)
            target = np.zeros(3) if sat is None else sat[:3] + sat[3:] * warn
            self._next += 1
            out.append(Threat(self._next, "satellite", target + u * speed * warn + perp * miss, -u * speed,
                              float(self.cfg["sat_radius_m"]), t, attack))
        return out


def reward_for(cfg):
    from rewards import OrbitReward, RewardConfig
    return OrbitReward(RewardConfig.for_orbit_env(cfg, pulse_energy_key="pulse_energy_j",
                                                  default_pulse_energy=10.0, w_pulse=0.0005))


def make_base(config=FLEET_CONFIG, render_mode=None, conjunctions=True):
    """The raw environment with Members 2 and 3 plugged in (no shield: the agents must learn).
    conjunctions: add crossing satellites (single-agent training; the fleet has real teammates)."""
    cfg = load_config(config)
    env = Member2Env(cfg, render_mode=render_mode, shield_enabled=False, reward_fn=reward_for(cfg))
    if conjunctions:
        env.generator = ConjunctionGenerator(env.generator, cfg)
    return env


def wrap(env, kind="continuous", pulse_every=PULSE_EVERY):
    env = BurnGate(env)
    env = MissFeatures(env)
    if kind == "discrete":
        return DiscreteActions(env, auto_pulse_every=pulse_every)
    return AutoPulse(env, every=pulse_every)


def make_env(kind="continuous", config=FLEET_CONFIG, seed=None, pulse_every=PULSE_EVERY):
    env = wrap(make_base(config), kind, pulse_every)
    if seed is not None:
        env.reset(seed=seed)
    return env
