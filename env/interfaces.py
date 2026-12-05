"""Interface contract (Section 3 of the work plan). Members 2 and 3 replace the stubs below.

Frames: every position/velocity is in the Hill/LVLH frame of the reference orbit,
x = radial, y = along-track, z = cross-track, metres and m/s.
"""
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class Threat:
    id: int
    kind: str              # "debris" | "meteoroid"
    pos: np.ndarray        # (3,) m
    vel: np.ndarray        # (3,) m/s
    radius: float          # m
    spawn_t: float = 0.0
    attack: bool = False   # spawned on a collision course (ground truth for evaluation, hidden from agents)


@dataclass
class Detection:
    threat_id: int
    pos: np.ndarray
    vel: np.ndarray


@dataclass
class Track:
    id: int
    pos: np.ndarray
    vel: np.ndarray
    cov: np.ndarray | None = field(default=None)   # Member 2's Kalman filter fills this


class ThreatGenerator(Protocol):
    def spawn(self, t: float, rng: np.random.Generator, sat: np.ndarray | None = None) -> list[Threat]: ...


class Sensor(Protocol):
    def scan(self, sat: np.ndarray, threats: list[Threat], rng: np.random.Generator) -> list[Detection]: ...


class Tracker(Protocol):
    def update(self, detections: list[Detection]) -> list[Track]: ...


class SafetyShield(Protocol):
    def filter(self, state: dict, action: np.ndarray) -> np.ndarray: ...


class RewardFn(Protocol):
    def __call__(self, prev: dict, action: np.ndarray, state: dict, info: dict) -> float: ...


# ---------------------------------------------------------------- stubs (Week 1)

class RangeSensor:
    """Stub: perfect detection of everything inside range, 360 deg, no noise."""

    def __init__(self, range_m: float):
        self.range_m = range_m

    def scan(self, sat, threats, rng):
        return [Detection(t.id, t.pos.copy(), t.vel.copy())
                for t in threats if np.linalg.norm(t.pos - sat[:3]) <= self.range_m]


class HoldTracker:
    """Stub: keeps the last pulse's detections and dead-reckons them between pulses."""

    def __init__(self, dt: float):
        self.dt, self.tracks = dt, []

    def update(self, detections):
        # shortcut: an empty pulse cannot clear old tracks; Member 2's tracker replaces this
        if detections:
            self.tracks = [Track(d.threat_id, d.pos.copy(), d.vel.copy()) for d in detections]
        else:
            for tr in self.tracks:
                tr.pos = tr.pos + tr.vel * self.dt
        return self.tracks


class IdentityShield:
    def filter(self, state, action):
        return action


def default_reward(prev, action, state, info):
    """Placeholder until Member 3 ships reward v1."""
    return 0.01 - 0.1 * info["dv"] - 0.002 * float(action[3] > 0) - 100.0 * info["collision"]
