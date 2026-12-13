"""Run trained policies with numpy only (no torch / stable-baselines3), for the app and the .exe.

agents/export.py turns every trained model into models/policies/<algo>.npz; load_policy() reads it.
Every policy offers the same small interface:

    reset()                   start of an episode (clears an LSTM state)
    act(obs)                  the action for the environment (dv (3,) or a discrete table index)
    dv_batch(obs (B, n))      the thrust each observation would get, as dv in m/s (B, 3), with the
                              burn gate applied: this is what the XAI methods explain
    value(obs)                the policy's own estimate of how good the situation is (critic)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from agents.tabular import ACTIONS, TabularPolicy
from wrappers.burn_gate import risky_any_batch, risky_slots
from wrappers.discrete_actions import build_table

TABLE = np.array(build_table())[:, :3]          # discrete action index -> dv fraction (x, y, z)
POLICY_DIR = Path(__file__).resolve().parent.parent / "models" / "policies"
RAW = 7 + 7 * 8                                  # raw OrbitEnv observation length (before MissFeatures)
ORDER = ["qlearning", "sarsa", "dqn", "a2c", "ppo", "rppo", "sac", "marl"]
INFO = {
    "qlearning": ("Q-learning", "tabular, off-policy TD", (255, 209, 102)),
    "sarsa": ("SARSA", "tabular, on-policy TD", (255, 128, 92)),
    "dqn": ("DQN", "deep Q-network, discrete burns", (240, 98, 160)),
    "a2c": ("A2C", "advantage actor-critic", (178, 140, 255)),
    "ppo": ("PPO", "proximal policy optimization", (84, 164, 255)),
    "rppo": ("Recurrent PPO", "PPO with LSTM memory", (45, 212, 205)),
    "sac": ("SAC", "soft actor-critic, off-policy", (112, 220, 120)),
    "marl": ("MAPPO", "multi-agent PPO, shared sensing", (200, 236, 92)),
    "rule": ("Rule-based", "Member 3 baseline, Pc threshold", (176, 190, 197)),
}


def _act(name, x):
    if name == "tanh":
        return np.tanh(x)
    if name == "relu":
        return np.maximum(x, 0.0)
    return x


class MLP:
    def __init__(self, Ws, bs, acts):
        # float32: about twice as fast as float64 on the CPU, matches PyTorch's own precision
        self.Ws = [np.ascontiguousarray(W, np.float32) for W in Ws]
        self.bs = [np.asarray(b, np.float32) for b in bs]
        self.acts = acts

    def __call__(self, x):
        for W, b, a in zip(self.Ws, self.bs, self.acts):
            x = _act(a, x @ W.T + b)
        return x


def _mlp(z, prefix):
    n = int(z[f"{prefix}_n"])
    acts = [str(a) for a in z[f"{prefix}_acts"]]
    return MLP([z[f"{prefix}_W{i}"] for i in range(n)], [z[f"{prefix}_b{i}"] for i in range(n)], acts)


class NumpyPolicy:
    def __init__(self, path, max_dv=1.0, range_m=800_000.0):
        z = np.load(path, allow_pickle=False)
        self.algo = str(z["algo"])
        self.name, self.blurb, self.color = INFO[self.algo]
        self.kind = "discrete" if self.algo == "dqn" else "continuous"
        self.mean, self.var, self.clip = z["obs_mean"], z["obs_var"], float(z["clip_obs"])
        self.max_dv, self.range_m = max_dv, range_m
        self.pi = _mlp(z, "pi")
        self.vf = _mlp(z, "vf") if "vf_n" in z else None
        self.qf = _mlp(z, "qf") if "qf_n" in z else None          # SAC critic Q(s, a)
        self.squash = self.algo == "sac"
        self.lstm = None
        if "lstm_Wih" in z:
            f32 = lambda *ks: tuple(np.asarray(z[k], np.float32) for k in ks)
            self.lstm = f32("lstm_Wih", "lstm_Whh", "lstm_b")
            self.vlstm = f32("vlstm_Wih", "vlstm_Whh", "vlstm_b") if "vlstm_Wih" in z else None
        self.reset()

    # ---------------------------------------------------------------- core
    def norm(self, obs):
        x = np.clip((np.asarray(obs, np.float64) - self.mean) / np.sqrt(self.var + 1e-8), -self.clip, self.clip)
        return x.astype(np.float32)

    def reset(self, seed=None):
        hs = self.lstm[1].shape[1] if self.lstm else 0
        self.h = np.zeros(hs, np.float32)
        self.c = np.zeros(hs, np.float32)
        self.vh, self.vc = np.zeros(hs, np.float32), np.zeros(hs, np.float32)
        self.h_before, self.c_before = self.h, self.c      # state the last decision was made with (for XAI)

    @staticmethod
    def _cell(x, h, c, W):
        Wih, Whh, b = W
        g = x @ Wih.T + h @ Whh.T + b
        i, f, gg, o = np.split(g, 4, axis=-1)                      # PyTorch gate order
        sig = lambda v: 1 / (1 + np.exp(-v))
        c2 = sig(f) * c + sig(i) * np.tanh(gg)
        return sig(o) * np.tanh(c2), c2

    def _head(self, xn, h=None, c=None):
        if self.lstm is not None:
            h = self.h_before if h is None else h
            c = self.c_before if c is None else c
            hb = np.broadcast_to(h, xn.shape[:-1] + h.shape[-1:])
            cb = np.broadcast_to(c, xn.shape[:-1] + c.shape[-1:])
            lat, c2 = self._cell(xn, hb, cb, self.lstm)
            return self.pi(lat), (lat, c2)
        return self.pi(xn), None

    def raw_batch(self, obs_batch):
        """Network output for a batch: action means (B, 3) or Q-values (B, 20). LSTM state is not advanced."""
        out, _ = self._head(self.norm(obs_batch))
        return out

    def act(self, obs, info=None):
        out, state = self._head(self.norm(obs)[None], self.h, self.c)
        if state is not None:
            self.h_before, self.c_before = self.h, self.c
            self.h, self.c = state[0][0], state[1][0]
            if self.vlstm is not None:
                self.vh, self.vc = self._cell(self.norm(obs), self.vh, self.vc, self.vlstm)
        out = out[0]
        if self.kind == "discrete":
            return int(np.argmax(out))
        return np.clip(np.tanh(out) if self.squash else out, -1.0, 1.0).astype(np.float32)

    def dv_batch(self, obs_batch):
        obs_batch = np.atleast_2d(obs_batch)
        out = self.raw_batch(obs_batch)
        if self.kind == "discrete":
            frac = TABLE[np.argmax(out, axis=1)]
        else:
            frac = np.clip(np.tanh(out) if self.squash else out, -1.0, 1.0)
        gate = risky_any_batch(np.asarray(obs_batch)[:, :RAW], self.range_m).astype(float)
        return frac * gate[:, None] * self.max_dv

    def value(self, obs):
        xn = self.norm(obs)
        if self.vf is not None:
            if self.lstm is not None and self.vlstm is not None:
                h, _ = self._cell(xn, self.vh, self.vc, self.vlstm)
                return float(self.vf(h[None])[0, 0])
            return float(self.vf(xn[None])[0, 0])
        if self.kind == "discrete":
            return float(self.raw_batch(np.asarray(obs)[None])[0].max())
        if self.qf is not None:
            a = self.act_no_state(obs)
            return float(self.qf(np.concatenate([xn, a])[None])[0, 0])
        return float("nan")

    def act_no_state(self, obs):
        out = self.raw_batch(np.asarray(obs)[None])[0]
        return np.clip(np.tanh(out) if self.squash else out, -1, 1)

    def q_values(self, obs):
        """Discrete agents: the value of every burn in the table (used for counterfactual text)."""
        return self.raw_batch(np.asarray(obs)[None])[0] if self.kind == "discrete" else None


class TabularRuntime(TabularPolicy):
    """Tabular Q-learning / SARSA with the same XAI interface as NumpyPolicy."""

    def __init__(self, path, algo, max_dv=1.0, range_m=800_000.0):
        z = np.load(path)
        super().__init__(z["q"], INFO[algo][0])
        self.algo = algo
        _, self.blurb, self.color = INFO[algo]
        self.max_dv, self.range_m = max_dv, range_m

    def dv_batch(self, obs_batch):
        from agents.tabular import discretize
        obs_batch = np.atleast_2d(obs_batch)
        idx = [ACTIONS[int(np.argmax(self.q[discretize(o)]))] for o in obs_batch]
        gate = risky_any_batch(np.asarray(obs_batch)[:, :RAW], self.range_m).astype(float)
        return TABLE[idx] * gate[:, None] * self.max_dv

    def value(self, obs):
        from agents.tabular import discretize
        return float(self.q[discretize(obs)].max())


def available(policy_dir=POLICY_DIR):
    return [a for a in ORDER if (Path(policy_dir) / f"{a}.npz").exists()]


def load_policy(algo, policy_dir=POLICY_DIR, max_dv=1.0, range_m=800_000.0):
    path = Path(policy_dir) / f"{algo}.npz"
    if algo in ("qlearning", "sarsa"):
        return TabularRuntime(path, algo, max_dv, range_m)
    return NumpyPolicy(path, max_dv, range_m)
