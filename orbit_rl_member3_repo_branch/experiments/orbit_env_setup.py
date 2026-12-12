"""Wiring for Member 1's real OrbitEnv (env/orbit_env.py).  Run from the repo root."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import numpy as np

from baselines import FallbackPredictor, make_rule_based
from baselines.rule_based import ThreatPicture, Track
from eval import UnnecessaryCriterion
from eval.agents import CallableAgent, build_registry
from eval.orbit_env_probe import OrbitEnvProbe
from rewards import OrbitReward, RewardConfig
from env.orbit_env import OrbitEnv, load_config
from member2 import Member2Env
from safety import CollisionPredictor

TEST_SEEDS_START = 100000
TRAIN_SEEDS_START = 1000
RISK_MISS_M = 20.0          # ~4x hard-body radius (5 m): a threat whose coasting miss is below this is a real risk
ASSUMED_SIGMA_M = 5.0       # OrbitEnv's stub tracker gives no covariance; placeholder until Member 2's Kalman filter


def base_reward_config(config: Any = None) -> RewardConfig:
    # 10 J at 0.0005 reward/J preserves the former 0.005-per-pulse cost.
    return RewardConfig.for_orbit_env(load_config(config), pulse_energy_key="pulse_energy_j",
                                      default_pulse_energy=10.0, w_pulse=0.0005)


def make_env_factory(config: Any = None, reward_cfg: Optional[RewardConfig] = None,
                     *, use_member2: bool = True, shield_enabled: bool = False,
                     sensor_config=None) -> Callable[[], OrbitEnvProbe]:
    """Fresh env (+ ground-truth probe) with Member 3's reward; ``config`` as for OrbitEnv."""
    def factory() -> OrbitEnvProbe:
        reward = OrbitReward(reward_cfg or base_reward_config(config))
        env = (Member2Env(config, reward_fn=reward, shield_enabled=shield_enabled,
                          sensor_config=sensor_config) if use_member2 else OrbitEnv(config, reward_fn=reward))
        return OrbitEnvProbe(env)
    return factory


def parse_obs(obs: np.ndarray, cfg: Dict[str, Any], info: Optional[dict] = None) -> ThreatPicture:
    """OrbitEnv obs = [sat pos km (3), sat vel m/s (3), fuel frac, K x (rel pos/range (3), rel vel km/s (3), valid)]."""
    K, rng_m = cfg["threat_slots"], cfg["sensor_range_m"]
    tracks = []
    estimates = (info or {}).get("track_estimates", [])
    for i in range(K):
        s = obs[7 + 7 * i: 14 + 7 * i]
        if s[6] > 0.5:
            cov = np.asarray(estimates[i]["cov"], float).copy() if i < len(estimates) else None
            sigma = float(np.sqrt(np.trace(cov[:3, :3]) / 3)) if cov is not None else ASSUMED_SIGMA_M
            tracks.append(Track(s[0:3].astype(float) * rng_m, s[3:6].astype(float) * 1e3, sigma, cov))
    return ThreatPicture(tracks, obs[0:3].astype(float) * 1e3, obs[3:6].astype(float))


def rule_based_factory(kind: str, cfg: Dict[str, Any], **kw: Any):
    kw.setdefault("dv_max", float(cfg["max_dv_per_step"]))
    kw.setdefault("dv_levels", (0.25, 0.5, 1.0))
    kw.setdefault("pulse_period", 2)
    kw.setdefault("predictor", CollisionPredictor(hard_body_radius=cfg["sat_radius_m"] + 0.5, sigma_vel=0.1))
    kw.setdefault("pos_deadband", 300.0)
    kw.setdefault("parse_with_info", lambda o, info: parse_obs(o, cfg, info))
    return make_rule_based(kind, parse=lambda o: parse_obs(o, cfg), **kw)


def default_registry(config: Any = None, checkpoints: Optional[Dict[str, str]] = None) -> Dict[str, Callable[[], Any]]:
    cfg = load_config(config)
    probe_env = OrbitEnv(config)
    reg = build_registry(probe_env, lambda kind: rule_based_factory(kind, cfg), checkpoints)
    return reg


def criterion() -> UnnecessaryCriterion:
    return UnnecessaryCriterion(dv_eps=1e-3, risk_miss=RISK_MISS_M)
