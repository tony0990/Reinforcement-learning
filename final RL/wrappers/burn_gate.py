"""Burn gate (Member 5), same idea as Member 4's training/dodge.py.
 
Why: OrbitEnv aims every threat using the satellite's current velocity, so burning all the time
dodges objects the agent has never seen (the "blind dodge"). The gate removes that shortcut:
thrust is zeroed unless a TRACKED threat is predicted to pass within `radius_m` during the
next `horizon_s` seconds. The pulse is never touched. No pulse -> no tracks -> no burn.
 
It reads only the raw observation (sat state 6, fuel 1, then K slots of
[rel pos / sensor range (3), rel vel km/s (3), valid (1)]), so it works the same in training
and in deployment. Put it directly above the raw env (and FuelLimit), BELOW MissFeatures.
"""
import gymnasium as gym
import numpy as np
 
HEAD = 7
SLOT = 7
 
 
def risky_slots(obs, range_m, radius_m=50.0, horizon_s=20.0):
    """Boolean mask (K,) of tracked threats predicted to pass within radius_m inside horizon_s."""
    slots = np.asarray(obs, dtype=float)[HEAD:].reshape(-1, SLOT)
    p, v = slots[:, 0:3] * range_m, slots[:, 3:6] * 1e3     # metres, m/s
    vv = np.einsum("ij,ij->i", v, v)
    valid = (slots[:, 6] > 0.5) & (vv > 1e-9)
    tca = np.where(valid, -np.einsum("ij,ij->i", p, v) / np.where(valid, vv, 1.0), 0.0)
    approaching = valid & (tca > 0)
    miss = np.where(approaching[:, None], p + v * tca[:, None], 0.0)
    return approaching & (tca <= horizon_s) & (np.linalg.norm(miss, axis=1) < radius_m)
 
 
def risky_any_batch(obs_batch, range_m, radius_m=50.0, horizon_s=20.0):
    """risky_slots(o).any() for every row of a (B, >=HEAD+K*SLOT) batch, vectorised."""
    obs_batch = np.asarray(obs_batch, dtype=float)
    k = (obs_batch.shape[1] - HEAD) // SLOT
    slots = obs_batch[:, HEAD:HEAD + k * SLOT].reshape(len(obs_batch), k, SLOT)
    p, v = slots[..., 0:3] * range_m, slots[..., 3:6] * 1e3
    vv = np.einsum("bij,bij->bi", v, v)
    valid = (slots[..., 6] > 0.5) & (vv > 1e-9)
    tca = np.where(valid, -np.einsum("bij,bij->bi", p, v) / np.where(valid, vv, 1.0), 0.0)
    approaching = valid & (tca > 0)
    miss = np.linalg.norm(p + v * tca[..., None], axis=-1)
    return (approaching & (tca <= horizon_s) & (miss < radius_m)).any(axis=1)


class BurnGate(gym.Wrapper):
    def __init__(self, env, radius_m=50.0, horizon_s=20.0):
        super().__init__(env)
        self.radius_m, self.horizon_s = radius_m, horizon_s
        self.range_m = float(env.unwrapped.cfg["sensor_range_m"])
        self._raw = None
 
    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._raw = obs
        return obs, info
 
    def step(self, action):
        action = np.array(action, dtype=np.float32)
        risky = risky_slots(self._raw, self.range_m, self.radius_m, self.horizon_s).any()
        if not risky:
            action[:3] = 0.0          # no tracked danger: no thrust (pulse kept)
        obs, r, terminated, truncated, info = self.env.step(action)
        self._raw = obs
        info["gated"] = not risky
        return obs, r, terminated, truncated, info
 
