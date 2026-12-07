"""Lightweight orbital-conjunction environment that follows the ORBIT-RL contract.

Simplifications (all deliberate, documented in README):
  * satellite: exact Clohessy-Wiltshire propagation in the Hill frame, impulsive burns,
    Tsiolkovsky fuel update;
  * threats: straight-line relative motion at 7-15 km/s (no CW curvature, no J2/drag);
  * threat schedule is pre-generated at reset() from the seed and is independent of the
    agent's actions -> identical scenarios for every agent evaluated with the same seed;
  * sensor: pulse detection probability ~ 1/(1+(R/R50)^4), noisy measurements fused
    by inverse-variance weighting (a stand-in for Member 2's sensor + Kalman tracker);
  * units: metres, seconds, m/s.

Step ``info`` contains the contract keys  dv, fuel_left, min_miss, collision, pulses
plus extras used by the evaluation suite:  pulse_energy, terminated, truncated,
threats_spawned_total, miss_events, truth_min_miss_coast, truth_tca, slot_lost.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

N_MEAN = 1.131e-3  # rad/s (~400 km LEO)
G0 = 9.80665


@dataclass
class MockConfig:
    dt: float = 5.0
    max_steps: int = 200
    spawn_rate: float = 0.1             # expected threats per step (difficulty knob)
    speed_range: Tuple[float, float] = (7e3, 15e3)   # m/s
    lead_time_range: Tuple[float, float] = (120.0, 300.0)  # s between spawn and closest approach
    impact_radius: float = 150.0        # m, threats aimed uniformly within this radius of the slot centre
    hard_body_radius: float = 15.0      # m
    dv_max: float = 0.5                 # m/s per step (norm)
    mass_dry: float = 500.0
    fuel_mass0: float = 50.0
    isp: float = 220.0
    sensor_r50: float = 1.2e6           # m, 50 % detection range
    sigma_pos: float = 15.0             # m
    sigma_vel: float = 0.3              # m/s
    pulse_energy: float = 1.0
    n_slots: int = 6
    truth_horizon: float = 400.0        # s, look-ahead for ground-truth risk
    slot_limit: float = 1000.0          # m, leaving the station-keeping box ends the episode (slot lost)

    def to_dict(self):
        return dataclasses.asdict(self)


def _cw_stm(dt: float, n: float = N_MEAN) -> np.ndarray:
    """Clohessy-Wiltshire state-transition matrix (x radial, y along-track, z cross-track)."""
    s, c = math.sin(n * dt), math.cos(n * dt)
    P = np.zeros((6, 6))
    P[0] = [4 - 3 * c, 0, 0, s / n, 2 * (1 - c) / n, 0]
    P[1] = [6 * (s - n * dt), 1, 0, -2 * (1 - c) / n, (4 * s - 3 * n * dt) / n, 0]
    P[2] = [0, 0, c, 0, 0, s / n]
    P[3] = [3 * n * s, 0, 0, c, 2 * s, 0]
    P[4] = [6 * n * (c - 1), 0, 0, -2 * s, 4 * c - 3, 0]
    P[5] = [0, 0, -n * s, 0, 0, c]
    return P


def _closest_approach(p: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    """(time of closest approach >=... may be negative, distance) of straight-line relative motion."""
    vv = float(v @ v)
    if vv < 1e-12:
        return 0.0, float(np.linalg.norm(p))
    t = -float(p @ v) / vv
    return t, float(np.linalg.norm(p + v * t))


def _segment_min_dist(p: np.ndarray, v: np.ndarray, dt: float) -> float:
    vv = float(v @ v)
    t = 0.0 if vv < 1e-12 else min(max(-float(p @ v) / vv, 0.0), dt)
    return float(np.linalg.norm(p + v * t))


class OrbitMockEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: Optional[MockConfig] = None,
                 reward_fn: Optional[Callable[..., float]] = None) -> None:
        super().__init__()
        self.cfg = config or MockConfig()
        self.reward_fn = reward_fn
        K = self.cfg.n_slots
        self.obs_dim = 7 + 8 * K
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)   # thrust xyz, pulse flag (>0 = pulse)
        self._phi = _cw_stm(self.cfg.dt)
        self._rng_sched = np.random.default_rng(0)
        self._rng_sensor = np.random.default_rng(1)

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        ss = np.random.SeedSequence(seed)
        s_sched, s_sens = ss.spawn(2)
        self._rng_sched, self._rng_sensor = np.random.default_rng(s_sched), np.random.default_rng(s_sens)
        c = self.cfg
        self.t_step = 0
        self.x = np.zeros(6)                       # sat state in Hill frame (slot = origin)
        self.fuel = c.fuel_mass0
        self.threats: List[Dict[str, Any]] = []
        self.tracks: Dict[int, Dict[str, Any]] = {}
        self.spawned = 0
        self.dv_total = 0.0
        self.pulses_total = 0
        self.schedule = self._make_schedule()
        self._spawn_due()
        return self._obs(), self._info(0.0, 0, [], False, False, False)

    def _make_schedule(self) -> List[List[Dict[str, Any]]]:
        c, rng = self.cfg, self._rng_sched
        sched: List[List[Dict[str, Any]]] = []
        for k in range(c.max_steps):
            items = []
            for _ in range(int(rng.poisson(c.spawn_rate))):
                u = rng.normal(size=3); u /= np.linalg.norm(u)
                speed = rng.uniform(*c.speed_range)
                lead = rng.uniform(*c.lead_time_range)
                a = rng.normal(size=3); a -= (a @ u) * u; a /= np.linalg.norm(a)
                b = a * c.impact_radius * math.sqrt(rng.uniform())
                t_spawn = k * c.dt
                items.append(dict(id=-1, vel=u * speed, pos=b - u * speed * lead, t_ca=t_spawn + lead))
            sched.append(items)
        return sched

    def _spawn_due(self) -> None:
        if self.t_step >= len(self.schedule):
            return
        for it in self.schedule[self.t_step]:
            th = dict(it); th["id"] = self.spawned
            self.spawned += 1
            self.threats.append(th)

    # ------------------------------------------------------------------- step
    def step(self, action):
        c = self.cfg
        a = np.clip(np.asarray(action, dtype=float).ravel(), -1, 1)
        if a.shape[0] < 4 or not np.all(np.isfinite(a)):
            a = np.zeros(4)
        prev = self._state_dict()

        # ground truth pre-action risk (for the unnecessary-manoeuvre criterion)
        truth_miss, truth_tca = self._truth_risk(self.x[:3], self.x[3:])

        # --- burn (impulsive, Tsiolkovsky) ---
        dv_cmd = a[:3] * c.dv_max
        n = float(np.linalg.norm(dv_cmd))
        if n > c.dv_max:
            dv_cmd *= c.dv_max / n
            n = c.dv_max
        mass = c.mass_dry + self.fuel
        dv_cap = c.isp * G0 * math.log(mass / c.mass_dry)
        if n > dv_cap and n > 0:
            dv_cmd *= dv_cap / n; n = dv_cap
        if n > 0:
            self.fuel = max(self.fuel - mass * (1 - math.exp(-n / (c.isp * G0))), 0.0)
        self.x[3:] += dv_cmd
        self.dv_total += n

        # --- pulse ---
        pulse = bool(a[3] > 0.0)
        if pulse:
            self.pulses_total += 1
            self._do_pulse()

        # --- propagate: threats (relative to sat) over [t, t+dt] ---
        t0 = self.t_step * c.dt
        miss_events: List[float] = []
        collision = False
        survivors = []
        for th in self.threats:
            p_rel = th["pos"] - self.x[:3]        # threat pos is in the same Hill frame (straight line)
            v_rel = th["vel"] - self.x[3:]
            t_ca, d_ca = _closest_approach(p_rel, v_rel)
            if t_ca <= c.dt:                       # closest approach occurs during/before this step
                d = _segment_min_dist(p_rel, v_rel, c.dt)
                miss_events.append(d)
                self.tracks.pop(th["id"], None)
                if d <= c.hard_body_radius:
                    collision = True
            else:
                survivors.append(th)
        # advance remaining threats and the tracks
        for th in survivors:
            th["pos"] = th["pos"] + th["vel"] * c.dt
        self.threats = survivors
        for tr in self.tracks.values():
            tr["pos"] = tr["pos"] + tr["vel"] * c.dt
            tr["var_p"] += tr["var_v"] * c.dt ** 2
        # satellite (CW) — threats keep Hill-frame positions; sat moves
        self.x = self._phi @ self.x
        self.t_step += 1
        self._spawn_due()

        truncated = (self.t_step >= c.max_steps) and not collision
        slot_lost = bool(np.linalg.norm(self.x[:3]) > c.slot_limit) and not collision
        terminated = collision or slot_lost

        # min_miss: predicted post-action miss (ground truth) of unresolved threats, and realised misses
        pred_miss, _ = self._truth_risk(self.x[:3], self.x[3:])
        cand = [d for d in ([pred_miss] + miss_events) if math.isfinite(d)]
        min_miss = min(cand) if cand else float("inf")

        info = self._info(n, int(pulse), miss_events, collision, terminated, truncated)
        info["min_miss"] = min_miss
        info["truth_min_miss_coast"] = truth_miss
        info["truth_tca"] = truth_tca
        info["slot_lost"] = slot_lost
        state = self._state_dict()
        r = 0.0
        if self.reward_fn is not None:
            r = float(self.reward_fn(prev, a, state, info))
            comps = getattr(self.reward_fn, "last_components", None)
            if comps is not None:
                info["reward_components"] = dict(comps)
        return self._obs(), r, terminated, truncated, info

    # ------------------------------------------------------------ helpers
    def _truth_risk(self, sat_p: np.ndarray, sat_v: np.ndarray) -> Tuple[float, float]:
        best_d, best_t = float("inf"), float("inf")
        for th in self.threats:
            t_ca, d = _closest_approach(th["pos"] - sat_p, th["vel"] - sat_v)
            if 0.0 < t_ca <= self.cfg.truth_horizon and d < best_d:
                best_d, best_t = d, t_ca
        return best_d, best_t

    def _do_pulse(self) -> None:
        c, rng = self.cfg, self._rng_sensor
        for th in self.threats:
            p_rel = th["pos"] - self.x[:3]
            R = float(np.linalg.norm(p_rel))
            p_det = 1.0 / (1.0 + (R / c.sensor_r50) ** 4)
            if rng.random() < p_det:
                v_rel = th["vel"] - self.x[3:]
                mp = p_rel + rng.normal(0, c.sigma_pos, 3)
                mv = v_rel + rng.normal(0, c.sigma_vel, 3)
                tr = self.tracks.get(th["id"])
                # tracks are stored in the *inertial Hill* frame so they survive satellite motion
                mp_abs, mv_abs = mp + self.x[:3], mv + self.x[3:]
                if tr is None:
                    self.tracks[th["id"]] = dict(pos=mp_abs, vel=mv_abs, var_p=c.sigma_pos ** 2, var_v=c.sigma_vel ** 2)
                else:
                    wp = (1 / tr["var_p"]) / (1 / tr["var_p"] + 1 / c.sigma_pos ** 2)
                    wv = (1 / tr["var_v"]) / (1 / tr["var_v"] + 1 / c.sigma_vel ** 2)
                    tr["pos"] = wp * tr["pos"] + (1 - wp) * mp_abs
                    tr["vel"] = wv * tr["vel"] + (1 - wv) * mv_abs
                    tr["var_p"] = 1 / (1 / tr["var_p"] + 1 / c.sigma_pos ** 2)
                    tr["var_v"] = 1 / (1 / tr["var_v"] + 1 / c.sigma_vel ** 2)

    def _state_dict(self) -> Dict[str, Any]:
        return {"sat": self.x.copy(), "pos": self.x[:3].copy(), "vel": self.x[3:].copy(), "fuel": self.fuel, "t": self.t_step * self.cfg.dt}

    def _info(self, dv, pulses, miss_events, collision, terminated, truncated) -> Dict[str, Any]:
        return dict(dv=float(dv), fuel_left=float(self.fuel), min_miss=float("inf"), collision=bool(collision),
                    pulses=int(pulses), pulse_energy=self.cfg.pulse_energy, terminated=bool(terminated),
                    truncated=bool(truncated), threats_spawned_total=int(self.spawned),
                    miss_events=list(miss_events), truth_min_miss_coast=float("inf"), truth_tca=float("inf"))

    def _obs(self) -> np.ndarray:
        c = self.cfg
        o = np.zeros(self.obs_dim, dtype=np.float32)
        o[0:3] = self.x[:3] / 1e3
        o[3:6] = self.x[3:]
        o[6] = self.fuel / c.fuel_mass0
        rows = []
        for tr in self.tracks.values():
            p, v = tr["pos"] - self.x[:3], tr["vel"] - self.x[3:]
            t_ca, _ = _closest_approach(p, v)
            if t_ca > 0:
                rows.append((t_ca, p, v, math.sqrt(tr["var_p"])))
        rows.sort(key=lambda r: r[0])
        for i, (_, p, v, sg) in enumerate(rows[: c.n_slots]):
            b = 7 + 8 * i
            o[b] = 1.0
            o[b + 1:b + 4] = p / 1e6
            o[b + 4:b + 7] = v / 1e4
            o[b + 7] = sg / 100.0
        return o


def parse_observation(obs: np.ndarray, n_slots: int = 6) -> Dict[str, Any]:
    """Decode the mock observation layout into physical units.

    Returns dict(sat_pos [m], sat_vel [m/s], fuel_frac, tracks=[dict(pos, vel, sigma_pos)]) where
    track pos/vel are relative to the satellite (threat - sat), in m and m/s.
    """
    obs = np.asarray(obs, dtype=float).ravel()
    tracks = []
    for i in range(n_slots):
        b = 7 + 8 * i
        if obs[b] > 0.5:
            tracks.append(dict(pos=obs[b + 1:b + 4] * 1e6, vel=obs[b + 4:b + 7] * 1e4, sigma_pos=obs[b + 7] * 100.0))
    return dict(sat_pos=obs[0:3] * 1e3, sat_vel=obs[3:6].copy(), fuel_frac=obs[6], tracks=tracks)
