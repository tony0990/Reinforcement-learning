"""Tabular Q-learning and SARSA on the fleet environment.

A table cannot take 111 real numbers, so the observation is abstracted into a small discrete
state built from the readable miss features (Member 5's MissFeatures):

    urgency   how much dv per second the most urgent threat needs (none / 4 bins)
    tca       time to its closest approach (4 bins)
    direction which axis and sign the escape burn points along (6)
    crowd     a second threat also needs a dodge (2)
    fuel      tank above / below 30% (2)

Actions are a subset of DQN's burn table: coast, or a half / full burn along one of the six axes.
The pulse fires every PULSE_EVERY steps on its own (same as every other agent).

    python -m agents.tabular --algo q --episodes 6000
    python -m agents.tabular --algo sarsa --episodes 6000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

HEAD, SLOT, K, F = 7, 7, 8, 6
FEAT0 = HEAD + SLOT * K                  # MissFeatures start here
ACTIONS = [0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]   # indices into DiscreteActions' table
ACTION_NAMES = ["coast"] + [f"{s} {d}" for s in ("half", "full") for d in ("+x", "-x", "+y", "-y", "+z", "-z")]
NEED_BINS = np.array([0.3, 0.8, 1.5])    # m/s per second of time left (need/5 is stored)
TCA_BINS = np.array([2.0, 4.0, 7.0])     # s
N_STATES = 2 + 4 * 4 * 6 * 2 * 2


def urgent(obs):
    """(slot index of the most urgent threat or -1, its features (6,), number of threats needing a dodge)."""
    f = np.asarray(obs[FEAT0:FEAT0 + F * K], float).reshape(K, F)
    need = f[:, 5]
    k = int(np.argmax(need))
    return (k if need[k] > 0 else -1), f[k], int((need > 0).sum())


def discretize(obs) -> int:
    fuel_low = int(obs[6] < 0.3)
    k, f, crowd = urgent(obs)
    if k < 0:
        return fuel_low                                      # calm: states 0 / 1
    need = f[5] * 5.0
    tca = f[0] * 30.0
    d = f[2:5]
    ax = int(np.argmax(np.abs(d)))
    direction = 2 * ax + (0 if d[ax] > 0 else 1)
    s = (int(np.searchsorted(NEED_BINS, need)) * 4 + int(np.searchsorted(TCA_BINS, tca))) * 6 + direction
    return 2 + ((s * 2 + int(crowd > 1)) * 2 + fuel_low)


def describe_state(s: int) -> str:
    if s < 2:
        return "calm" + (", fuel low" if s else "")
    s -= 2
    fuel_low, s = s % 2, s // 2
    crowd, s = s % 2, s // 2
    direction, s = s % 6, s // 6
    tca_b, need_b = s % 4, s // 4
    need_txt = ["<0.3", "0.3-0.8", "0.8-1.5", ">1.5"][need_b]
    tca_txt = ["<2 s", "2-4 s", "4-7 s", ">7 s"][tca_b]
    dir_txt = ["+x", "-x", "+y", "-y", "+z", "-z"][direction]
    return (f"threat needs {need_txt} m/s/s, impact {tca_txt}, escape {dir_txt}"
            + (", 2+ threats" if crowd else "") + (", fuel low" if fuel_low else ""))


class TabularPolicy:
    """Greedy policy from a saved Q table. act() returns the DiscreteActions index."""
    kind = "discrete"

    def __init__(self, q: np.ndarray, name="Q-learning"):
        self.q, self.name = q, name

    @classmethod
    def load(cls, path, name=None):
        z = np.load(path)
        return cls(z["q"], name or str(z["name"]))

    def reset(self, seed=None):
        pass

    def act(self, obs, info=None):
        return ACTIONS[int(np.argmax(self.q[discretize(obs)]))]

    def q_values(self, obs):
        return self.q[discretize(obs)]


def train(algo="q", episodes=6000, alpha=0.1, gamma=0.98, eps0=1.0, eps1=0.02, seed=0, out="models/zoo"):
    from fleet.common import make_env
    env = make_env("discrete")
    rng = np.random.default_rng(seed)
    q = np.zeros((N_STATES, len(ACTIONS)))
    visits = np.zeros_like(q)
    log, t0 = [], time.time()
    for ep in range(episodes):
        eps = max(eps1, eps0 - (eps0 - eps1) * ep / (0.7 * episodes))
        obs, _ = env.reset(seed=seed * 1_000_000 + ep)
        s = discretize(obs)
        pick = lambda st: int(rng.integers(len(ACTIONS))) if rng.random() < eps else int(np.argmax(q[st]))
        a = pick(s)
        ret, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(ACTIONS[a])
            ret += r
            s2 = discretize(obs)
            done = term or trunc
            a2 = pick(s2)
            if term:
                target = r
            elif algo == "q":
                target = r + gamma * q[s2].max()            # off-policy: best next action
            else:
                target = r + gamma * q[s2, a2]              # on-policy: the action actually taken next
            visits[s, a] += 1
            lr = max(alpha, 1.0 / visits[s, a])
            q[s, a] += lr * (target - q[s, a])
            s, a = s2, a2
        log.append(dict(episode=ep, ret=ret, length=env.unwrapped.steps, collision=bool(info["collision"]),
                        eps=eps, dv=float(env.unwrapped.dv_used), time_s=time.time() - t0))
        if ep % 200 == 0:
            last = log[-200:]
            print(f"{algo} ep {ep} eps {eps:.2f} return {np.mean([l['ret'] for l in last]):.1f} "
                  f"survival {1 - np.mean([l['collision'] for l in last]):.2f}", flush=True)
    name = "Q-learning" if algo == "q" else "SARSA"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "qlearning" if algo == "q" else "sarsa"
    np.savez(out / f"{tag}.npz", q=q, visits=visits, name=name)
    (out / f"{tag}_curve.json").write_text(json.dumps(log))
    return q


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["q", "sarsa"], default="q")
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.algo, a.episodes, seed=a.seed)
