"""Stop the "blind dodge", and make threats readable (Member 4). NumPy + gymnasium only.

Why: OrbitEnv aims every threat using the satellite's current velocity, so burning all the time
dodges objects the agent has never seen (several trained runs survived with 0 pulses).

Both pieces are computed from the raw observation only, so training and deployment
(LoadedAgent.act) do exactly the same thing. Nothing in Member 1's env is changed.

* burn gate        thrust is zeroed unless a TRACKED threat is predicted to pass within
                   gate_radius_m during the next gate_horizon_s seconds. No pulse -> no tracks -> no burn.
* threat features  time to closest approach and the miss vector of every slot, on a readable scale
                   (in the raw observation a 3 m miss is about 0.000004).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

HEAD = 7            # sat position (3), sat velocity (3), fuel fraction (1)
SLOT = 7            # rel position / sensor range (3), rel velocity km/s (3), valid (1)
EXTRA = 5           # per slot: miss vector (3), time to closest approach (1), risky (1)
GATE_RADIUS_M = 50.0
GATE_HORIZON_S = 20.0
MISS_SCALE_M = 50.0


def closest_approach(obs, range_m: float):
    """(tca seconds (K,), miss vector metres (K,3), approaching mask (K,)) for one raw observation."""
    slots = np.asarray(obs, dtype=float)[HEAD:].reshape(-1, SLOT)
    p, v = slots[:, 0:3] * range_m, slots[:, 3:6] * 1e3
    vv = np.einsum("ij,ij->i", v, v)
    valid = (slots[:, 6] > 0.5) & (vv > 1e-9)
    tca = np.where(valid, -np.einsum("ij,ij->i", p, v) / np.where(valid, vv, 1.0), 0.0)
    approaching = valid & (tca > 0)
    miss = np.where(approaching[:, None], p + v * tca[:, None], 0.0)
    return np.where(approaching, tca, 0.0), miss, approaching


def risky_slots(obs, range_m, radius_m=GATE_RADIUS_M, horizon_s=GATE_HORIZON_S):
    tca, miss, approaching = closest_approach(obs, range_m)
    return approaching & (tca <= horizon_s) & (np.linalg.norm(miss, axis=1) < radius_m)


def gate_action(action, obs, range_m, radius_m=GATE_RADIUS_M, horizon_s=GATE_HORIZON_S):
    """Copy of `action` with the thrust removed when nothing tracked is dangerous. The pulse is kept."""
    out = np.array(action, dtype=np.float32)
    if not risky_slots(obs, range_m, radius_m, horizon_s).any():
        out[:3] = 0.0
    return out


def add_features(obs, range_m, radius_m=GATE_RADIUS_M, horizon_s=GATE_HORIZON_S):
    """Raw observation + EXTRA numbers per threat slot."""
    tca, miss, approaching = closest_approach(obs, range_m)
    extra = np.zeros((len(tca), EXTRA))
    extra[:, 0:3] = np.clip(miss / MISS_SCALE_M, -4.0, 4.0)
    extra[:, 3] = np.clip(tca / horizon_s, 0.0, 2.0)
    extra[:, 4] = risky_slots(obs, range_m, radius_m, horizon_s)
    return np.concatenate([np.asarray(obs, dtype=np.float32), extra.ravel().astype(np.float32)])


class DodgeWrapper(gym.Wrapper):
    """Applies the burn gate and/or the extra features around OrbitEnv."""

    def __init__(self, env, gate=True, features=True, radius_m=GATE_RADIUS_M, horizon_s=GATE_HORIZON_S):
        super().__init__(env)
        self.gate, self.features = gate, features
        self.radius_m, self.horizon_s = radius_m, horizon_s
        self.range_m = float(env.unwrapped.cfg["sensor_range_m"])
        self._raw = None
        if features:
            n = env.observation_space.shape[0]
            n += (n - HEAD) // SLOT * EXTRA
            self.observation_space = spaces.Box(-np.inf, np.inf, (n,), np.float32)

    def _out(self, obs):
        self._raw = obs
        return add_features(obs, self.range_m, self.radius_m, self.horizon_s) if self.features else obs

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._out(obs), info

    def step(self, action):
        if self.gate:
            action = gate_action(action, self._raw, self.range_m, self.radius_m, self.horizon_s)
        obs, r, terminated, truncated, info = self.env.step(action)
        return self._out(obs), r, terminated, truncated, info
