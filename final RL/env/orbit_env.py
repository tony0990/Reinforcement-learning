from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from threats.generator import ThreatGenerator
from .dynamics import burn, cw_stm, mean_motion, swept_miss
from .interfaces import HoldTracker, IdentityShield, RangeSensor, default_reward

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
CULL_M = 20_000.0   # a threat that has passed and is this far away is forgotten


def load_config(config=None) -> dict:
    """default.yaml, overridden by a YAML path or a dict (nested 'threats' merged key by key)."""
    cfg = yaml.safe_load((CONFIG_DIR / "default.yaml").read_text())
    over = yaml.safe_load(Path(config).read_text()) if isinstance(config, (str, Path)) else (config or {})
    for k, v in over.items():
        cfg[k] = {**cfg[k], **v} if isinstance(v, dict) else v
    return cfg


class OrbitEnv(gym.Env):
    """Satellite collision avoidance in the Hill frame.

    action  (4,) in [-1, 1]: dv along x/y/z (times max_dv_per_step), pulse if action[3] > 0
    obs     sat state (6, km and m/s) + fuel fraction (1) + threat_slots x [rel pos/range (3),
            rel vel km/s (3), valid (1)], nearest tracks first
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 12}

    def __init__(self, config=None, render_mode=None, sensor=None, tracker=None, shield=None, reward_fn=None):
        self.cfg = c = load_config(config)
        self.render_mode = render_mode
        self.dt, self.K = c["dt"], c["threat_slots"]
        self.n = mean_motion(c["altitude_km"] * 1e3)
        self.stm = cw_stm(self.n, self.dt)
        self.generator = ThreatGenerator(c["threats"], self.dt)
        self.sensor = sensor or RangeSensor(c["sensor_range_m"])
        self._tracker_arg = tracker
        self.shield = shield or IdentityShield()
        self.reward_fn = reward_fn or default_reward
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (7 + 7 * self.K,), np.float32)
        self._renderer = None

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        c = self.cfg
        self.sat = np.zeros(6)
        self.fuel = float(c["fuel_kg"])
        self.steps, self.t = 0, 0.0
        self.threats, self.tracks = [], []
        self.tracker = self._tracker_arg or HoldTracker(self.dt)
        self.generator.reset(self.np_random)
        self.dv_used, self.pulses, self.total_reward = 0.0, 0, 0.0
        self.last_action, self.last_dv, self.last_reward = np.zeros(4), np.zeros(3), 0.0
        self.pulse_step, self.burns, self.collided = -99, [], False
        self.info = self._info(0.0, np.inf, False)
        if self._renderer:
            self._renderer.reset()
        return self._obs(), self.info

    def step(self, action):
        c = self.cfg
        prev = self._state()
        a = self.shield.filter(prev, np.clip(np.asarray(action, dtype=float), -1, 1))
        dv_cmd = a[:3] * c["max_dv_per_step"]
        mag = float(np.linalg.norm(dv_cmd))
        dv_vec = np.zeros(3)
        if mag > 1e-9 and self.fuel > 0:
            got, self.fuel = burn(mag, c["dry_mass_kg"], self.fuel, c["isp_s"])
            dv_vec = dv_cmd / mag * got
            self.sat[3:] += dv_vec
            self.burns.append(self.sat[:3].copy())
        dv = float(np.linalg.norm(dv_vec))
        self.dv_used += dv

        sat0 = self.sat[:3].copy()
        self.sat = self.stm @ self.sat
        min_miss, collision = np.inf, False
        for th in self.threats:
            nxt = th.pos + th.vel * self.dt
            miss = swept_miss(th.pos - sat0, nxt - self.sat[:3])
            min_miss = min(min_miss, miss)
            collision |= miss < c["sat_radius_m"] + th.radius
            th.pos = nxt
        self.steps += 1
        self.t += self.dt
        # drop threats that have passed and are moving away, then spawn new ones aimed at the satellite
        self.threats = [th for th in self.threats
                        if not (np.linalg.norm(th.pos - self.sat[:3]) > CULL_M and (th.pos - self.sat[:3]) @ th.vel > 0)]
        self.threats += self.generator.spawn(self.t, self.np_random, self.sat)

        pulse = a[3] > 0
        detections = self.sensor.scan(self.sat, self.threats, self.np_random) if pulse else []
        if pulse:
            self.pulses += 1
            self.pulse_step = self.steps
        alive = {th.id for th in self.threats}
        self.tracks = [tr for tr in self.tracker.update(detections) if tr.id in alive]

        self.collided = bool(collision)
        self.info = self._info(dv, min_miss, self.collided)
        reward = float(self.reward_fn(prev, a, self._state(), self.info))
        self.last_action, self.last_dv, self.last_reward = a, dv_vec, reward
        self.total_reward += reward
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, self.collided, self.steps >= c["max_steps"], self.info

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from render.renderer import Renderer
            self._renderer = Renderer(self)
        return self._renderer.render(self.render_mode)

    def close(self):
        if self._renderer:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------------ helpers
    def _info(self, dv, min_miss, collision):
        return {"dv": dv, "fuel_left": self.fuel, "min_miss": float(min_miss),
                "collision": collision, "pulses": self.pulses}

    def _state(self):
        return {"sat": self.sat.copy(), "fuel": self.fuel, "t": self.t, "tracks": list(self.tracks)}

    def _obs(self):
        rng_m = self.cfg["sensor_range_m"]
        slots = np.zeros((self.K, 7))
        rel = sorted(((tr.pos - self.sat[:3], tr.vel - self.sat[3:]) for tr in self.tracks),
                     key=lambda pv: np.linalg.norm(pv[0]))[: self.K]
        for i, (p, v) in enumerate(rel):
            slots[i] = [*(p / rng_m), *(v / 1e3), 1.0]
        head = [*(self.sat[:3] / 1e3), *self.sat[3:], self.fuel / self.cfg["fuel_kg"]]
        return np.concatenate([head, slots.ravel()]).astype(np.float32)
