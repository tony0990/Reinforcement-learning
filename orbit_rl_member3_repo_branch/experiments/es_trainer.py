"""Self-contained evolution-strategies trainer used as a *stand-in learner* for the reward ablation.

Real PPO/SAC/DQN (Members 4/5) are not available without the repo and need torch/SB3.  The ablation
framework only needs "train a policy under reward variant X, then evaluate it with the common protocol",
so the trainer is pluggable (``Trainer`` protocol).  Findings from this trainer describe how the reward
shapes *this* small policy class on the *mock* environment, not PPO on OrbitEnv.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Protocol

import numpy as np

from orbit_mock import parse_observation

N_FEAT = 17
THRUST_SCALE = 0.2


def features(obs: np.ndarray) -> np.ndarray:
    """Mock-environment features (observation layout of orbit_mock)."""
    d = parse_observation(obs)
    f = np.zeros(N_FEAT)
    tr = d["tracks"]
    if tr:
        t0 = tr[0]
        p, v = t0["pos"], t0["vel"]
        vv = float(v @ v)
        tca = -float(p @ v) / vv if vv > 1e-9 else 0.0
        m = p + v * tca
        f[0] = 1.0
        f[1] = min(max(tca, 0) / 300.0, 3.0)
        f[2:5] = np.clip(m / 100.0, -5, 5)
        f[5] = min(np.linalg.norm(m) / 100.0, 5.0)
        f[6:9] = v / (np.linalg.norm(v) + 1e-9)
        f[9] = min(len(tr) / 6.0, 1.0)
    f[10:13] = np.clip(d["sat_pos"] / 1e3, -5, 5)
    f[13:16] = np.clip(d["sat_vel"], -5, 5)
    f[16] = d["fuel_frac"]
    return f


def n_params(nf: int = N_FEAT) -> int:
    return (nf + 1) * 4


N_PIC_FEAT = 23


def picture_features(pic, fuel_frac: float, miss_scale: float = 50.0, pos_scale: float = 1e3) -> np.ndarray:
    """Environment-agnostic features from a ThreatPicture (used for OrbitEnv): the approaching track with the
    smallest time-to-closest-approach, its predicted miss vector, and two unit vectors n1, n2 perpendicular to the
    approach direction (so a *linear* policy can express "burn sideways" even when the miss vector is ~0, as for
    attackers), plus satellite position/velocity and fuel."""
    f = np.zeros(N_PIC_FEAT)
    best = None
    for t in pic.tracks:
        v = np.asarray(t.rel_vel, float); p = np.asarray(t.rel_pos, float)
        vv = float(v @ v)
        if vv < 1e-9:
            continue
        tca = -float(p @ v) / vv
        if tca > 0 and (best is None or tca < best[0]):
            best = (tca, p, v)
    if best is not None:
        tca, p, v = best
        m = p + v * tca
        u = v / (np.linalg.norm(v) + 1e-12)
        ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        n1 = np.cross(u, ref); n1 /= (np.linalg.norm(n1) + 1e-12)
        n2 = np.cross(u, n1)
        f[0] = 1.0
        f[1] = min(tca / 10.0, 3.0)
        f[2:5] = np.clip(m / miss_scale, -5, 5)
        f[5] = min(np.linalg.norm(m) / miss_scale, 5.0)
        f[6:9] = u
        f[9] = min(len(pic.tracks) / 8.0, 1.0)
        f[17:20] = n1 * (1.0 if f[1] < 1.2 else 0.3)       # stronger "dodge now" signal when TCA <= ~12 s
        f[20:23] = n2 * (1.0 if f[1] < 1.2 else 0.3)
    f[10:13] = np.clip(np.asarray(pic.sat_pos, float) / pos_scale, -5, 5)
    f[13:16] = np.clip(np.asarray(pic.sat_vel, float), -5, 5)
    f[16] = fuel_frac
    return f


def forward(theta: np.ndarray, f: np.ndarray, thrust_scale: float = None) -> np.ndarray:
    """Linear-tanh policy: a = tanh(W f + b); thrust components scaled by THRUST_SCALE."""
    nf = f.shape[0]
    W = theta[:nf * 4].reshape(nf, 4)
    b = theta[nf * 4:]
    out = np.tanh(f @ W + b)
    out[:3] *= THRUST_SCALE if thrust_scale is None else thrust_scale          # max 0.1 m/s per step: constant thrust otherwise accumulates and ejects the satellite
    return out


class ESPolicyAgent:
    """Deterministic policy from a parameter vector (adapter-compatible)."""
    def __init__(self, theta: np.ndarray, name: str = "es_policy", feature_fn=None, thrust_scale: float = None) -> None:
        self.theta, self.name = np.asarray(theta, float), name
        self.feature_fn, self.thrust_scale = feature_fn or features, thrust_scale

    def reset(self, seed=None) -> None: ...

    def act(self, obs, info=None):
        return forward(self.theta, self.feature_fn(obs), self.thrust_scale).astype(np.float32)


class Trainer(Protocol):
    def train(self, env_factory: Callable, seed: int) -> "ESPolicyAgent": ...


@dataclass
class ESConfig:
    iterations: int = 40
    pairs: int = 8              # antithetic pairs -> 2*pairs rollouts per iteration
    episodes_per_eval: int = 3
    sigma: float = 0.05
    lr: float = 0.05
    init_scale: float = 0.3
    train_seed_base: int = 1000


class ESTrainer:
    @staticmethod
    def init_theta(rng, scale: float = 0.3, nf: int = N_FEAT) -> np.ndarray:
        """Prior: coast (zero thrust weights) and pulse on (positive pulse bias).  Without it a random policy
        burns constantly and leaves the slot, giving ES no learning signal."""
        th = np.zeros(n_params(nf))
        th[nf * 4 + 3] = 0.5
        return th

    def __init__(self, cfg: Optional[ESConfig] = None, feature_fn=None, thrust_scale: float = None, n_features: int = N_FEAT) -> None:
        self.cfg = cfg or ESConfig()
        self.n_features = n_features
        self.feature_fn, self.thrust_scale = feature_fn or features, thrust_scale
        self.history: List[float] = []

    def _rollout(self, env, theta, seeds) -> float:
        tot = 0.0
        for s in seeds:
            obs, _ = env.reset(seed=int(s))
            done = False
            while not done:
                obs, r, te, tr, _ = env.step(forward(theta, self.feature_fn(obs), self.thrust_scale))
                tot += r
                done = te or tr
        return tot / len(seeds)

    def train(self, env_factory: Callable, seed: int) -> ESPolicyAgent:
        c = self.cfg
        rng = np.random.default_rng(seed)
        env = env_factory()                                  # training env (never reused for evaluation)
        theta = self.init_theta(rng, c.init_scale, self.n_features)
        self.history = []
        for it in range(c.iterations):
            seeds = [c.train_seed_base + seed * 100000 + it * c.episodes_per_eval + j for j in range(c.episodes_per_eval)]
            eps = rng.normal(size=(c.pairs, n_params(self.n_features)))
            rets = np.zeros((c.pairs, 2))
            for k in range(c.pairs):                         # common random numbers: same seeds for every member
                rets[k, 0] = self._rollout(env, theta + c.sigma * eps[k], seeds)
                rets[k, 1] = self._rollout(env, theta - c.sigma * eps[k], seeds)
            flat = rets.ravel()
            ranks = np.argsort(np.argsort(flat)).reshape(rets.shape) / (flat.size - 1) - 0.5   # centred ranks
            grad = ((ranks[:, 0] - ranks[:, 1])[:, None] * eps).sum(0) / (c.pairs * 2 * c.sigma)
            theta = theta + c.lr * grad * c.sigma * 2
            self.history.append(float(flat.mean()))
        return ESPolicyAgent(theta, feature_fn=self.feature_fn, thrust_scale=self.thrust_scale)
