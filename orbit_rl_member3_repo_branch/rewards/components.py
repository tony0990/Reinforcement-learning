"""Individual reward components (pure functions, no state, no I/O).

Notation: d = miss distance [m], dv = delta-v magnitude [m/s], r = position
deviation from the station-keeping slot [m].  Each function returns a *signed
contribution* to the reward (penalties are negative).
"""
from __future__ import annotations

import math
from typing import Optional

from .config import RewardConfig


def finite(x: Optional[float], default: float = 0.0) -> float:
    """Return float(x) if finite else ``default`` (guards NaN/inf/None/garbage)."""
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


# --- A. survival ------------------------------------------------------------
def survival_reward(cfg: RewardConfig, collided: bool, horizon_reached: bool, early_terminated: bool = False) -> float:
    """r_surv = w_s * 1[alive] + w_T * 1[horizon reached alive] - w_e * 1[early end, no collision].

    The per-step term is not paid on a terminal failing step; the terminal bonus is paid only on the single
    step where the episode ends by reaching the horizon without collision (never farmable); an early
    non-collision termination (e.g. slot lost) earns no bonus and pays ``w_early_termination`` once.
    """
    if collided:
        return 0.0
    if early_terminated:
        return -cfg.w_early_termination
    r = cfg.w_survival
    if horizon_reached:
        r += cfg.w_terminal_survival
    return r


# --- B. fuel ----------------------------------------------------------------
def fuel_penalty(cfg: RewardConfig, dv: float) -> float:
    """r_fuel = -w_f * dv/dv_ref - w_m * 1[dv > eps]   (<= 0)."""
    dv = max(finite(dv), 0.0)
    pen = cfg.w_fuel * dv / max(cfg.dv_ref, 1e-12)
    if dv > cfg.dv_eps:
        pen += cfg.w_maneuver
    return -pen


# --- C. collision -----------------------------------------------------------
def collision_penalty(cfg: RewardConfig, collided: bool) -> float:
    """r_col = -w_c * 1[collision]; the episode terminates so it is paid once."""
    return -cfg.w_collision if collided else 0.0


def close_approach_penalty(cfg: RewardConfig, min_miss: Optional[float]) -> float:
    """Smooth, bounded penalty for being inside the safety ellipsoid.

    u = clip((d_safe - d) / (d_safe - d_hard), 0, 1);   r_close = -w_close * u^p

    * u = 0 for d >= d_safe  (no effect far away, so it never competes with
      station-keeping when nothing is near);
    * u = 1 for d <= d_hard  (saturates: bounded, no 1/d singularity);
    * continuous and monotone in d (usable gradient for the learner).
    ``min_miss`` None / NaN / inf means "no threat in range" -> 0.
    """
    if min_miss is None:
        return 0.0
    try:
        d = float(min_miss)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(d):          # inf = nothing near; NaN = invalid
        return 0.0
    span = max(cfg.d_safe - cfg.d_hard, 1e-9)
    u = min(max((cfg.d_safe - d) / span, 0.0), 1.0)
    return -cfg.w_close * (u ** cfg.close_exponent)


# --- D. station keeping -----------------------------------------------------
def station_keeping_reward(cfg: RewardConfig, deviation: Optional[float],
                           min_miss: Optional[float] = None) -> float:
    """r_sk = w_sk * exp(-(r/sigma)^2) * gate,  gate = 1[d >= d_safe] if enabled.

    The gate removes the reward while a threat is inside the safety radius, so
    the agent is never paid for holding a slot that conflicts with an
    avoidance manoeuvre.  Unknown deviation -> 0 (no reward, no penalty).
    """
    if deviation is None:
        return 0.0
    r = finite(deviation, default=float("nan"))
    if math.isnan(r):
        return 0.0
    if cfg.station_gate and min_miss is not None:
        d = finite(min_miss, default=float("inf"))
        if d < cfg.d_safe:
            return 0.0
    return cfg.w_station * math.exp(-((max(r, 0.0) / max(cfg.station_sigma, 1e-9)) ** 2))


# --- E. sensing -------------------------------------------------------------
def sensing_cost(cfg: RewardConfig, pulses: float, pulse_energy: Optional[float] = None) -> float:
    """r_pulse = -w_p * pulses * energy_per_pulse.

    Deliberately small (default 0.02 vs. a close-approach penalty up to 2.0 per
    step and a collision penalty of 100): one pulse that averts a single
    saturated close approach pays for 100 pulses, so sensing stays worthwhile.
    """
    n = max(finite(pulses), 0.0)
    e = finite(pulse_energy, cfg.default_pulse_energy) if pulse_energy is not None else cfg.default_pulse_energy
    return -cfg.w_pulse * n * max(e, 0.0)
