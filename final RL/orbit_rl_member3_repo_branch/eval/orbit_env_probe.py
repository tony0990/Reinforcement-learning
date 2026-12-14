"""Evaluation-side probe for Member 1's OrbitEnv: adds the ground-truth info keys the evaluator needs
WITHOUT modifying OrbitEnv (reads only its public attributes ``threats``, ``sat``, ``dt``, ``generator``).

Added to ``info`` on every step:
  threats_spawned_total  threats generated so far this episode (generator id counter minus its value at reset)
  pulses                 OVERRIDDEN to the per-step count (OrbitEnv's own info['pulses'] is cumulative; kept as pulses_cumulative)
  miss_events            realised closest-approach distance [m] of every threat whose pass has completed
                         (minimum of the env's own per-step swept miss over the threat's lifetime)
  truth_min_miss_coast   ground-truth miss distance [m] if the satellite coasts, for the nearest-in-time
                         approaching threat within ``truth_horizon`` s, evaluated BEFORE the action (inf if none)
  truth_tca              its time to closest approach [s]

Ground truth is for evaluation only and is never given to an agent.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from env.dynamics import swept_miss


class OrbitEnvProbe:
    def __init__(self, env: Any, truth_horizon: float = 30.0) -> None:
        self.env, self.truth_horizon = env, truth_horizon
        self.action_space, self.observation_space = env.action_space, env.observation_space
        self._life_min: Dict[int, float] = {}
        self._seen: set = set()
        self._resolved: set = set()
        self._id_base, self._pulses_prev = 0, 0

    # gym-style passthrough
    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._life_min, self._seen = {}, set()
        self._resolved = set()
        self._id_base = self._raw_spawned()          # the generator's id counter is NOT reset between episodes
        self._pulses_prev = 0
        info = dict(info)
        info.update(threats_spawned_total=self._spawned(), miss_events=[], truth_min_miss_coast=float("inf"),
                    truth_tca=float("inf"))
        return obs, info

    def close(self):
        if hasattr(self.env, "close"):
            self.env.close()

    @staticmethod
    def agent_info(info):
        """Estimated telemetry only; evaluation truth must never enter a policy."""
        allowed = {"dv", "fuel_left", "pulses", "pulses_cumulative", "track_estimates",
                   "sensor_energy_j", "pulse_energy_j", "shield_status", "shield_interventions",
                   "shield_risk_before", "shield_risk_after"}
        return {key: value for key, value in info.items() if key in allowed}

    def _raw_spawned(self) -> int:
        gen = getattr(self.env, "generator", None)
        return int(gen._next_id) if gen is not None and hasattr(gen, "_next_id") else 0

    def _spawned(self) -> int:
        gen = getattr(self.env, "generator", None)
        if gen is not None and hasattr(gen, "_next_id"):
            return self._raw_spawned() - self._id_base
        return len(self._seen)

    def _truth(self) -> Tuple[float, float]:
        sat = self.env.sat
        best = (float("inf"), float("inf"))
        for th in self.env.threats:
            p, v = th.pos - sat[:3], th.vel - sat[3:]
            vv = float(v @ v)
            if vv < 1e-12:
                continue
            t = -float(p @ v) / vv
            if 0.0 < t <= self.truth_horizon:
                d = float(np.linalg.norm(p + v * t))
                if d < best[0]:
                    best = (d, t)
        return best

    def step(self, action):
        env = self.env
        truth_d, truth_t = self._truth()                              # pre-action ground truth
        sat0 = env.sat[:3].copy()                                     # burns change velocity only
        tracked_before = {track.id for track in env.tracks}
        pre = [(th.id, th.pos.copy(), th.vel.copy(), th.radius) for th in env.threats]
        obs, r, term, trunc, info = env.step(action)
        sat1 = env.sat[:3]
        collisions = []
        for tid, pos, vel, radius in pre:                               # replicate the env's swept-miss per threat
            m = swept_miss(pos - sat0, pos + vel * env.dt - sat1)
            if m < env.cfg["sat_radius_m"] + radius:
                collisions.append(dict(threat_id=tid, tracked_before_action=tid in tracked_before,
                                       swept_miss_m=float(m)))
            if tid not in self._resolved:
                self._life_min[tid] = min(self._life_min.get(tid, float("inf")), m)
            self._seen.add(tid)
        for th in env.threats:
            self._seen.add(th.id)
        alive = {th.id: th for th in env.threats}
        events: List[float] = []
        for tid in list(self._life_min):
            th = alive.get(tid)
            passed = th is None or float((th.pos - sat1) @ (th.vel - env.sat[3:])) >= 0.0   # receding or culled
            if passed or any(item["threat_id"] == tid for item in collisions):
                events.append(self._life_min.pop(tid))
                self._resolved.add(tid)
        info = dict(info)
        cum = int(info.get("pulses", 0))
        info["pulses_cumulative"] = cum
        info["pulses"] = cum - self._pulses_prev           # OrbitEnv reports a running total; the evaluator needs per-step
        self._pulses_prev = cum
        info.update(threats_spawned_total=self._spawned(), miss_events=events, truth_min_miss_coast=truth_d,
                    truth_tca=truth_t, collision_diagnostics=collisions)
        comps = getattr(getattr(env, "reward_fn", None), "last_components", None)
        if comps is not None:
            info["reward_components"] = dict(comps)
        return obs, r, term, trunc, info
