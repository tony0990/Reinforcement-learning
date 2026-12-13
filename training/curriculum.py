"""Curriculum learning for ORBIT-RL (Member 4).

Three pieces, none of which needs torch or Stable-Baselines3 (so the worker processes of a
SubprocVecEnv stay light, which matters on Windows where every worker re-imports everything):

* Stage                 one difficulty level (threat overrides, auto-pulse, sensor noise, ...)
* CurriculumWrapper     gym wrapper that applies a Stage to the OrbitEnv at the next reset()
* CurriculumScheduler   decides when to move to the next stage (pure Python, unit-tested)

The SB3 callback that drives them during training is in training/callbacks.py.
"""
from __future__ import annotations

import copy
import warnings
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"

# Keys of OrbitEnv.cfg that OrbitEnv reads again on every step/reset, so they can be changed live.
# (dt, sensor_range_m, threat_slots, altitude_km are baked into the env/obs space at construction.)
DYNAMIC_KEYS = ("max_steps", "max_dv_per_step", "sat_radius_m", "fuel_kg", "isp_s", "dry_mass_kg")


@dataclass
class Stage:
    name: str
    threats: dict = field(default_factory=dict)    # overrides of cfg["threats"]
    env: dict = field(default_factory=dict)        # overrides of DYNAMIC_KEYS (e.g. max_steps)
    auto_pulse: bool = False                       # True = full visibility (pulse every step)
    sensor_noise: float = 0.0                      # sensor.set_noise_scale(x), or sensor.noise_scale = x
    min_timesteps: int = 0
    max_timesteps: int | None = None
    promote_survival: float = 0.9
    index: int = 0


def load_stages(path=None, total_timesteps: int = 1_000_000, fixed: bool = False):
    """Read configs/curriculum.yaml -> (list[Stage], window). `fixed` = promote on max_frac only."""
    path = Path(path) if path else CONFIG_DIR / "curriculum.yaml"
    raw = yaml.safe_load(path.read_text())
    stages = []
    for i, s in enumerate(raw["stages"]):
        s = dict(s)
        min_f, max_f = s.pop("min_frac", 0.0), s.pop("max_frac", None)
        st = Stage(index=i, min_timesteps=int(min_f * total_timesteps),
                   max_timesteps=None if max_f is None else int(max_f * total_timesteps), **s)
        if fixed:
            st.promote_survival = 2.0     # survival can never reach this, so only the timeout fires
        stages.append(st)
    return stages, int(raw.get("window", 50))


class CurriculumScheduler:
    """Pure-Python promotion logic. Feed it episode outcomes; ask it whether to advance."""

    def __init__(self, stages: list[Stage], window: int = 50):
        self.stages, self.window = stages, window
        self.idx, self.stage_start = 0, 0
        self.results = deque(maxlen=window)
        self.last_reason = ""

    @property
    def stage(self) -> Stage:
        return self.stages[self.idx]

    def record(self, stage_idx: int, survived: bool):
        """Episodes that finished under an older stage are ignored."""
        if stage_idx == self.idx:
            self.results.append(float(survived))

    def survival(self) -> float:
        return float(np.mean(self.results)) if self.results else float("nan")

    def maybe_promote(self, num_timesteps: int) -> bool:
        if self.idx >= len(self.stages) - 1:
            return False
        s, spent = self.stage, num_timesteps - self.stage_start
        good = (spent >= s.min_timesteps and len(self.results) >= self.window
                and self.survival() >= s.promote_survival)
        timeout = s.max_timesteps is not None and spent >= s.max_timesteps
        if not (good or timeout):
            return False
        self.last_reason = f"survival {self.survival():.2f}" if good else f"timeout after {spent} steps"
        self.idx += 1
        self.stage_start = num_timesteps
        self.results.clear()
        return True


class CurriculumWrapper(gym.Wrapper):
    """Applies a Stage to an OrbitEnv. `set_stage(dict)` is callable through VecEnv.env_method;
    the change takes effect at the next reset(), so no episode changes rules half-way.

    Mutates env.cfg in place (the ThreatGenerator holds a reference to cfg["threats"]).
    Adds info["stage"] to every step so the callback knows which stage an episode ran under."""

    def __init__(self, env: gym.Env, initial_stage: dict | None = None):
        super().__init__(env)
        self._base = copy.deepcopy(env.unwrapped.cfg)
        self._stage = Stage(name="base")
        self._pending = Stage(**initial_stage) if initial_stage else None
        self._warned = False

    def set_stage(self, stage: dict):
        self._pending = Stage(**stage)

    def _apply(self, st: Stage):
        bad = set(st.env) - set(DYNAMIC_KEYS)
        if bad:
            raise ValueError(f"stage '{st.name}': cannot change {sorted(bad)} at runtime; allowed: {DYNAMIC_KEYS}")
        cfg = self.env.unwrapped.cfg
        cfg["threats"].clear()
        cfg["threats"].update(copy.deepcopy(self._base["threats"]))
        cfg["threats"].update(copy.deepcopy(st.threats))
        for k in DYNAMIC_KEYS:
            cfg[k] = st.env.get(k, self._base[k])
        u = self.env.unwrapped
        if hasattr(u.sensor, "set_noise_scale"):
            u.sensor.set_noise_scale(st.sensor_noise)
        elif hasattr(u.sensor, "noise_scale"):
            u.sensor.noise_scale = st.sensor_noise
        elif st.sensor_noise > 0 and not self._warned:
            warnings.warn("sensor has no set_noise_scale()/noise_scale; the curriculum's sensor_noise is ignored")
            self._warned = True
        # Member 3's reward pays the horizon bonus at cfg.horizon_t; keep it in step with this stage's max_steps
        rcfg = getattr(u.reward_fn, "cfg", None)
        if rcfg is not None and getattr(rcfg, "horizon_t", None) is not None:
            rcfg.horizon_t = float(cfg["max_steps"]) * float(cfg["dt"])
        self._stage = st

    def reset(self, *, seed=None, options=None):
        if self._pending is not None:
            self._apply(self._pending)
            self._pending = None
        tracker = getattr(self.env.unwrapped, "_tracker_arg", None)   # OrbitEnv reuses this instance every episode
        if tracker is not None and hasattr(tracker, "reset"):
            try:
                tracker.reset()
            except TypeError:
                pass
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, {**info, "stage": self._stage.index}

    def step(self, action):
        if self._stage.auto_pulse:
            action = np.array(action, dtype=np.float32)
            action[3] = 1.0
        obs, r, terminated, truncated, info = self.env.step(action)
        return obs, r, terminated, truncated, {**info, "stage": self._stage.index}


def stage_dicts(stages: list[Stage]) -> list[dict]:
    return [asdict(s) for s in stages]
