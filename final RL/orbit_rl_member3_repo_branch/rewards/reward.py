"""Central reward aggregation: ``reward(prev, action, state, info) -> float``."""
from __future__ import annotations

import math
import warnings
from typing import Any, Dict, Mapping, Optional

import numpy as np

from .components import (close_approach_penalty, collision_penalty, finite, fuel_penalty,
                         sensing_cost, station_keeping_reward, survival_reward)
from .config import RewardConfig

COMPONENT_NAMES = ("survival", "fuel", "collision", "close_approach", "station_keeping", "sensing")


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a mapping or attribute container; ``default`` if absent."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


class OrbitReward:
    """Callable reward implementing the interface contract.

    ``__call__(prev, action, state, info) -> float``.  After each call,
    ``last_components`` holds the six signed contributions (for logging /
    Member 3's reward-component plots) and ``last_missing`` the optional
    fields that were not available.

    Terminal handling: the episode end is read from ``info`` (``collision``,
    ``terminated``, ``truncated``).  The terminal survival bonus is paid only
    when ``truncated`` (horizon reached) and not collided; early termination without collision pays
    ``w_early_termination`` instead.
    """

    def __init__(self, cfg: Optional[RewardConfig] = None) -> None:
        self.cfg = cfg or RewardConfig()
        self.last_components: Dict[str, float] = {k: 0.0 for k in COMPONENT_NAMES}
        self.last_missing: tuple = ()
        self._warned: set = set()

    # -- helpers -------------------------------------------------------------
    def _deviation(self, state: Any, missing: list) -> Optional[float]:
        pos = _get(state, self.cfg.pos_key)
        if pos is None:
            missing.append(self.cfg.pos_key)
            return None
        try:
            arr = np.asarray(pos, dtype=float).ravel()
        except (TypeError, ValueError):
            missing.append(self.cfg.pos_key)
            return None
        if self.cfg.pos_key == "sat" and arr.size == 6:
            arr = arr[:3]  # OrbitEnv.sat includes velocity; station keeping uses position only.
        n = float(np.linalg.norm(arr))
        return n if math.isfinite(n) else None

    def components(self, prev: Any, action: Any, state: Any, info: Optional[Mapping[str, Any]]) -> Dict[str, float]:
        c = self.cfg
        info = info or {}
        missing: list = []
        collided = bool(_get(info, c.collision_key, False))
        terminated = bool(_get(info, c.terminated_key, collided))
        truncated = bool(_get(info, c.truncated_key, False))
        if c.horizon_t is not None:
            t_now = finite(_get(state, c.time_key), default=float("nan"))
            truncated = truncated or (not math.isnan(t_now) and t_now >= c.horizon_t - 1e-9)
        horizon_reached = truncated and not collided
        early = terminated and not truncated and not collided

        dv = _get(info, c.dv_key)
        if dv is None:
            missing.append(c.dv_key)
        if c.pulse_source == "action":
            try:
                pulses = float(np.asarray(action, dtype=float).ravel()[3] > 0)
            except (TypeError, ValueError, IndexError):
                pulses = None
                missing.append("action[3]")
        else:
            pulses = _get(info, c.pulses_key)
            if pulses is None:
                missing.append(c.pulses_key)
        min_miss = _get(info, c.min_miss_key)
        if min_miss is None:
            missing.append(c.min_miss_key)

        comps = {
            "survival": survival_reward(c, collided, horizon_reached, early),
            "fuel": fuel_penalty(c, finite(dv)),
            "collision": collision_penalty(c, collided),
            "close_approach": close_approach_penalty(c, min_miss),
            "station_keeping": station_keeping_reward(c, self._deviation(state, missing), min_miss),
            "sensing": sensing_cost(c, finite(pulses), _get(info, c.pulse_energy_key)),
        }
        self.last_missing = tuple(missing)
        for m in missing:
            if m not in self._warned:
                self._warned.add(m)
                warnings.warn(f"OrbitReward: optional field '{m}' missing; related term treated as 0", RuntimeWarning)
        return comps

    def __call__(self, prev: Any, action: Any, state: Any, info: Optional[Mapping[str, Any]] = None) -> float:
        comps = self.components(prev, action, state, info)
        self.last_components = comps
        total = sum(comps.values())
        if not math.isfinite(total):          # cannot happen with sanitised inputs; belt and braces
            total = 0.0
        return float(min(max(total, -self.cfg.reward_clip), self.cfg.reward_clip))


_DEFAULT = OrbitReward()


def make_reward_for_env(env_cfg, **overrides) -> OrbitReward:
    """Reward preconfigured for OrbitEnv; pass ``env.cfg`` (the loaded config dict)."""
    return OrbitReward(RewardConfig.for_orbit_env(env_cfg, **overrides))


def make_reward(cfg: Optional[RewardConfig] = None) -> OrbitReward:
    return OrbitReward(cfg)


def reward(prev: Any, action: Any, state: Any, info: Optional[Mapping[str, Any]] = None) -> float:
    """Module-level function matching the contract, using default weights."""
    return _DEFAULT(prev, action, state, info)
