"""Reward configuration.

Every weight is documented with its intended scale.  All per-step terms are
designed to live in roughly [-2, +0.1]; episode-level terms (collision,
terminal survival) are one-off and dominate the return, so that
"never collide" is always the first-order objective.

Initial values are *proposals* (see REPORT.md, section "Weight selection and
tuning strategy"); they have NOT been tuned against the real OrbitEnv.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping


@dataclass
class RewardConfig:
    # --- A. survival -------------------------------------------------------
    w_survival: float = 0.05          # reward per step alive  (300 steps -> +15)
    w_terminal_survival: float = 10.0  # paid ONCE when the horizon is reached alive
    # --- C. collision (terminal) -------------------------------------------
    w_collision: float = 100.0         # paid ONCE on collision; ~ 7x max survival return
    w_early_termination: float = 100.0 # paid ONCE if the episode ends early WITHOUT collision (e.g. slot lost)
    # --- B. fuel / delta-v -------------------------------------------------
    w_fuel: float = 0.2                # per dv_ref of delta-v
    dv_ref: float = 0.1                # m/s, a "typical" avoidance burn
    w_maneuver: float = 0.02           # fixed cost per burn (discourages dithering)
    dv_eps: float = 1e-4               # m/s, below this a burn is "no burn"
    # --- C. close approach -------------------------------------------------
    w_close: float = 0.5               # max per-step penalty, reached at d <= d_hard
    d_hard: float = 15.0               # m, hard-body radius (collision distance)
    d_safe: float = 150.0              # m, safety radius (10x d_hard); no penalty beyond
    close_exponent: float = 2.0        # shape of the ramp between d_hard and d_safe
    # --- D. station keeping -------------------------------------------------
    w_station: float = 0.3             # max per-step reward, at zero deviation
    station_sigma: float = 100.0       # m, length scale of the Gaussian well (~ half the slot box)
    station_gate: bool = True          # no station-keeping reward while d < d_safe
    # --- E. sensing pulse ---------------------------------------------------
    w_pulse: float = 0.02              # per unit pulse energy
    default_pulse_energy: float = 1.0  # used when info has no pulse energy
    # --- numerical safety ---------------------------------------------------
    reward_clip: float = 1000.0        # |reward| never exceeds this
    # --- field names (so the reward adapts to Member 1's actual state layout)
    pos_key: str = "pos"
    min_miss_key: str = "min_miss"
    dv_key: str = "dv"
    collision_key: str = "collision"
    pulses_key: str = "pulses"
    pulse_energy_key: str = "pulse_energy"
    time_key: str = "t"
    pulse_source: str = "info"          # "info": info[pulses] is per-step (mock); "action": pulse = action[3] > 0 (OrbitEnv: info[pulses] is cumulative)
    horizon_t: float | None = None      # episode horizon in seconds; if set, the horizon bonus is paid when state[time_key] >= horizon_t
    terminated_key: str = "terminated"
    truncated_key: str = "truncated"

    # ------------------------------------------------------------------
    @classmethod
    def for_orbit_env(cls, env_cfg: Mapping[str, Any], **overrides: Any) -> "RewardConfig":
        """Preset for Member 1's OrbitEnv (verified against env/orbit_env.py, commit 4a0810c).

        * state = {sat (6,), fuel, t, tracks}; info = {dv, fuel_left, min_miss, collision, pulses(cumulative)}
        * min_miss is the *realised* swept miss distance of the step (inf if no threat), not a prediction
        * only termination is collision; truncation at max_steps*dt
        Scales: hard-body ~ sat_radius (5 m); safety scale 200 m (radial/cross-track semi-axis of the safety
        ellipsoid); a dodge costs ~2-3 m/s (README), so w_fuel*dv/dv_ref ~ 0.75 per dodge vs 100 per collision; per-step survival 0.05 makes dying early cost ~30.
        Weights are untuned proposals for this environment.
        """
        d = dict(pos_key="sat", pulse_source="action", horizon_t=float(env_cfg["max_steps"]) * float(env_cfg["dt"]),
                 w_survival=0.05, w_terminal_survival=10.0, w_collision=100.0, w_early_termination=0.0,
                 w_fuel=0.3, dv_ref=1.0, w_maneuver=0.02, w_close=1.0, d_hard=float(env_cfg["sat_radius_m"]),
                 d_safe=float(env_cfg["safety_ellipsoid_m"][0]), w_station=0.02, station_sigma=1000.0,
                 w_pulse=0.005, default_pulse_energy=1.0)
        d.update(overrides)
        return cls(**d)

    def replace(self, **kw: Any) -> "RewardConfig":
        return dataclasses.replace(self, **kw)

    def without(self, component: str) -> "RewardConfig":
        """Return a copy with one component switched off (for ablation)."""
        if component not in ABLATION_ZEROING:
            raise KeyError(f"unknown component {component!r}; choose from {list(ABLATION_ZEROING)}")
        return self.replace(**{k: 0.0 for k in ABLATION_ZEROING[component]})

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RewardConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise KeyError(f"unknown reward config keys: {sorted(unknown)}")
        return cls(**dict(d))


# Which weights to zero for each ablation.
ABLATION_ZEROING = {
    "fuel": ("w_fuel", "w_maneuver"),
    "close_approach": ("w_close",),
    "station_keeping": ("w_station",),
    "sensing": ("w_pulse",),
}

ABLATION_VARIANTS = ("full", "no_fuel", "no_close_approach", "no_station_keeping", "no_sensing")


def variant_config(base: RewardConfig, variant: str) -> RewardConfig:
    """Map an ablation variant name to a concrete config."""
    if variant == "full":
        return base
    table = {"no_fuel": "fuel", "no_close_approach": "close_approach",
             "no_station_keeping": "station_keeping", "no_sensing": "sensing"}
    return base.without(table[variant])


def load_reward_config(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> RewardConfig:
    """Load from YAML (a top-level ``reward:`` section is accepted, so the file
    can be merged into Member 1's env YAML) and apply ``overrides``."""
    d: Dict[str, Any] = {}
    if path is not None:
        import yaml
        source = Path(path)
        if not source.is_absolute() and not source.exists():
            source = Path(__file__).resolve().parents[1] / source
        with open(source) as f:
            raw = yaml.safe_load(f) or {}
        d = dict(raw.get("reward", raw))
    if overrides:
        d.update(overrides)
    return RewardConfig.from_dict(d)
