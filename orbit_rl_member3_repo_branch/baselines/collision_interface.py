"""Seam between the rule-based baseline and Member 2's collision-prediction utility.

Member 2's real function names/signatures are NOT known (no repo access).  The baseline
therefore depends only on the ``CollisionPredictor`` protocol below.  Once Member 2's
utility is available, wrap it with ``CallablePredictorAdapter`` (one line) -- no change
to the policy is needed.

``FallbackPredictor`` is a temporary, clearly-labelled stand-in (2-D encounter-plane
Gaussian collision probability, constant-density approximation).  It exists ONLY so that
this module can be tested; do not report results from it as "Member 2's Pc".
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class ThreatAssessment:
    tca: float                 # s, time to closest approach (>0 means in the future)
    miss_distance: float       # m
    collision_probability: float  # in [0, 1]

    def is_valid(self) -> bool:
        return all(math.isfinite(x) for x in (self.tca, self.miss_distance, self.collision_probability)) \
            and 0.0 <= self.collision_probability <= 1.0 and self.miss_distance >= 0.0


@runtime_checkable
class CollisionPredictor(Protocol):
    def assess(self, rel_pos: np.ndarray, rel_vel: np.ndarray, sigma_pos: float) -> ThreatAssessment: ...


class FallbackPredictor:
    """Pc ~= (R^2 / (2 sigma^2)) * exp(-d^2 / (2 sigma^2))  (isotropic encounter-plane Gaussian).

    ``sigma`` = position uncertainty projected on the encounter plane, inflated by the
    velocity uncertainty over the time to closest approach.
    """

    def __init__(self, hard_body_radius: float = 15.0, sigma_vel: float = 0.3, min_sigma: float = 1.0) -> None:
        self.R, self.sigma_vel, self.min_sigma = hard_body_radius, sigma_vel, min_sigma

    def assess(self, rel_pos, rel_vel, sigma_pos: float) -> ThreatAssessment:
        p, v = np.asarray(rel_pos, float), np.asarray(rel_vel, float)
        vv = float(v @ v)
        if vv < 1e-12:
            return ThreatAssessment(float("inf"), float(np.linalg.norm(p)), 0.0)
        tca = -float(p @ v) / vv
        d = float(np.linalg.norm(p + v * tca))
        sig = max(math.hypot(sigma_pos, self.sigma_vel * max(tca, 0.0)), self.min_sigma)
        pc = min(1.0, (self.R ** 2) / (2 * sig ** 2) * math.exp(-min(d ** 2 / (2 * sig ** 2), 700.0)))
        return ThreatAssessment(tca, d, pc)


class CallablePredictorAdapter:
    """Wrap Member 2's function.  ``fn`` must return either a ThreatAssessment, a mapping with keys
    (tca, miss_distance, collision_probability) or a 3-tuple in that order; ``call`` maps our arguments
    onto Member 2's actual signature, e.g. ``lambda p, v, s: fn(state_obj)``.
    """

    def __init__(self, fn: Callable[..., Any], call: Optional[Callable[..., Any]] = None) -> None:
        self.fn, self.call = fn, call

    def assess(self, rel_pos, rel_vel, sigma_pos) -> ThreatAssessment:
        out = self.call(self.fn, rel_pos, rel_vel, sigma_pos) if self.call else self.fn(rel_pos, rel_vel, sigma_pos)
        if isinstance(out, ThreatAssessment):
            return out
        if isinstance(out, Mapping):
            return ThreatAssessment(float(out["tca"]), float(out["miss_distance"]), float(out["collision_probability"]))
        t, d, pc = out
        return ThreatAssessment(float(t), float(d), float(pc))
