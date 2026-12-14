"""Rule-based collision-avoidance baseline (non-learning, deterministic).

Architecture (decision and selection are separate):
  ThresholdPolicy   -- "should we manoeuvre?"  max Pc over threats  >  threshold.
  ManeuverSelector  -- "which burn?"  smallest-dv candidate that brings the Pc of *every*
                       tracked threat (not only the triggering one) below ``threshold * margin``.
  RuleBasedAgent    -- ties them together, plus a fixed-period sensing schedule, and converts the
                       burn into the environment action vector through an ``ActionAdapter``.

Thresholds: 1e-4 (industry-style) and 1e-5 (conservative).

Assumptions / limitations (see README): the burn is evaluated with the straight-line relative
motion model (valid for ~10 km/s encounters over minutes), tracks come from the sensor/tracker
and may be missing (an unseen threat cannot trigger a manoeuvre), sensing is on a fixed schedule
(the baseline has no learned sensing policy), and there is no return-to-slot burn by default.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .collision_interface import CollisionPredictor, FallbackPredictor, ThreatAssessment

INDUSTRY_THRESHOLD = 1e-4
CONSERVATIVE_THRESHOLD = 1e-5


@dataclass
class Track:
    rel_pos: np.ndarray        # threat - satellite [m]
    rel_vel: np.ndarray        # [m/s]
    sigma_pos: float = 0.0
    cov: Optional[np.ndarray] = None  # Member 2's full relative state covariance


def assess_track(predictor, track, dv=None):
    velocity = track.rel_vel if dv is None else track.rel_vel - dv
    if track.cov is not None:
        return predictor.assess(track.rel_pos, velocity, track.sigma_pos, covariance=track.cov)
    return predictor.assess(track.rel_pos, velocity, track.sigma_pos)


@dataclass
class ThreatPicture:
    tracks: List[Track] = field(default_factory=list)
    sat_pos: Optional[np.ndarray] = None
    sat_vel: Optional[np.ndarray] = None


class ThresholdPolicy:
    """Decision rule: manoeuvre iff the largest valid Pc exceeds ``threshold``."""

    def __init__(self, threshold: float) -> None:
        if not (0.0 < threshold < 1.0):
            raise ValueError("threshold must be in (0, 1)")
        self.threshold = threshold

    def should_maneuver(self, assessments: Sequence[Optional[ThreatAssessment]]) -> bool:
        valid = [a for a in assessments if a is not None and a.is_valid() and a.tca > 0]
        return bool(valid) and max(a.collision_probability for a in valid) > self.threshold


def _directions() -> np.ndarray:
    """Deterministic set of 26 unit directions (faces, edges, corners of a cube)."""
    ds = [np.array(d, float) for d in np.ndindex(3, 3, 3)]
    out = []
    for d in ds:
        v = d - 1.0
        if np.any(v):
            out.append(v / np.linalg.norm(v))
    out.sort(key=lambda u: (0 if np.count_nonzero(u) == 1 else 1, tuple(np.round(u, 6))))   # axis directions first
    return np.array(out)


class ManeuverSelector:
    """Select the cheapest burn that keeps *all* threats below ``target`` after the burn."""

    def __init__(self, predictor: CollisionPredictor, dv_levels: Sequence[float] = (0.05, 0.1, 0.2, 0.5),
                 safety_margin: float = 0.1) -> None:
        self.predictor = predictor
        self.dv_levels = tuple(sorted(dv_levels))
        self.margin = safety_margin
        self.directions = _directions()
        self.last_status = "idle"

    def _max_pc(self, tracks: Sequence[Track], dv: np.ndarray) -> float:
        worst = 0.0
        for t in tracks:
            a = assess_track(self.predictor, t, dv)    # burn changes relative velocity by -dv
            if not a.is_valid():
                return 1.0                                                        # invalid prediction -> assume worst
            if a.tca > 0:
                worst = max(worst, a.collision_probability)
        return worst

    def select(self, tracks: Sequence[Track], threshold: float) -> Optional[np.ndarray]:
        """Return the dv vector [m/s], or None if coasting is best.  ``last_status`` records why."""
        target = threshold * self.margin
        coast = self._max_pc(tracks, np.zeros(3))
        best: Tuple[float, Optional[np.ndarray]] = (coast, None)
        for mag in self.dv_levels:                    # ascending cost
            feasible: List[Tuple[float, int, np.ndarray]] = []
            for i, u in enumerate(self.directions):
                dv = u * mag
                pc = self._max_pc(tracks, dv)
                if pc < best[0] * 0.999:
                    best = (pc, dv)
                if pc < target:
                    feasible.append((pc, i, dv))
            if feasible:
                feasible.sort(key=lambda f: (f[0], f[1]))       # lowest Pc, deterministic tie-break
                self.last_status = "safe"
                return feasible[0][2]
        if best[1] is None:
            self.last_status = "no_improvement"
            return None
        self.last_status = "best_effort"                         # no burn reaches the target; take the best one
        return best[1]


class RuleBasedAgent:
    """Agent exposing ``reset(seed)`` and ``act(obs, info=None) -> action``.

    ``parse`` converts the environment observation into a ``ThreatPicture`` (environment-specific,
    injected so that Member 1's real observation layout can be plugged in).
    ``to_action(dv_vector, pulse)`` converts a burn into an env action (default: the mock/continuous
    layout [thrust_xyz in [-1,1] scaled by dv_max, pulse flag]).
    """

    def __init__(self, threshold: float, predictor: Optional[CollisionPredictor] = None,
                 parse: Optional[Callable[[Any], ThreatPicture]] = None,
                 dv_max: float = 0.5, pulse_period: int = 5, safety_margin: float = 0.1,
                 dv_levels: Sequence[float] = (0.05, 0.1, 0.2, 0.5),
                 to_action: Optional[Callable[[Optional[np.ndarray], bool], np.ndarray]] = None,
                 station_keeping: bool = True, pos_deadband: float = 100.0, vel_deadband: float = 0.1,
                 return_time: float = 300.0,
                 parse_with_info: Optional[Callable[[Any, Optional[dict]], ThreatPicture]] = None) -> None:
        self.policy = ThresholdPolicy(threshold)
        self.predictor = predictor or FallbackPredictor()
        self.selector = ManeuverSelector(self.predictor, [d for d in dv_levels if d <= dv_max], safety_margin)
        self.parse = parse
        self.parse_with_info = parse_with_info
        self.dv_max = dv_max
        self.pulse_period = max(int(pulse_period), 1)
        self.station_keeping, self.pos_deadband, self.vel_deadband, self.return_time = (
            station_keeping, pos_deadband, vel_deadband, return_time)
        self.to_action = to_action or self._default_action
        self._k = 0
        self.last_assessments: List[ThreatAssessment] = []
        self.name = f"rule_based_{threshold:g}"

    def reset(self, seed: Optional[int] = None) -> None:       # deterministic: seed unused
        self._k = 0
        self.last_assessments = []

    def _default_action(self, dv: Optional[np.ndarray], pulse: bool) -> np.ndarray:
        a = np.zeros(4, dtype=np.float32)
        if dv is not None:
            a[:3] = np.clip(dv / self.dv_max, -1, 1)
        a[3] = 1.0 if pulse else -1.0
        return a

    def assess(self, picture: ThreatPicture) -> List[Optional[ThreatAssessment]]:
        out: List[Optional[ThreatAssessment]] = []
        for t in picture.tracks:
            try:
                out.append(assess_track(self.predictor, t))
            except Exception:           # invalid/missing prediction data must never crash the agent
                out.append(None)
        return out

    def act(self, obs: Any, info: Optional[dict] = None) -> np.ndarray:
        picture = (self.parse_with_info(obs, info) if self.parse_with_info else
                   self.parse(obs) if self.parse else obs)
        pulse = (self._k % self.pulse_period == 0)
        self._k += 1
        assessments = self.assess(picture)
        self.last_assessments = [a for a in assessments if a is not None]
        dv = None
        if self.policy.should_maneuver(assessments):
            tracks = [t for t, a in zip(picture.tracks, assessments) if a is not None]
            dv = self.selector.select(tracks, self.policy.threshold)
        if dv is None and self.station_keeping:
            dv = self._recovery(picture)
        return self.to_action(dv, pulse)

    def _recovery(self, picture: ThreatPicture) -> Optional[np.ndarray]:
        """Slot-restoring burn when no avoidance burn is needed (PD on a velocity target).

        v_target = -r/return_time if |r| > pos_deadband else 0;  dv = v_target - v  when |dv| exceeds the
        velocity deadband.  Rejected if it would push any tracked threat above the manoeuvre threshold.
        Disable with ``station_keeping=False`` (pure collision-avoidance baseline).
        """
        if picture.sat_pos is None or picture.sat_vel is None:
            return None
        r, v = np.asarray(picture.sat_pos, float), np.asarray(picture.sat_vel, float)
        v_t = -r / self.return_time if np.linalg.norm(r) > self.pos_deadband else np.zeros(3)
        dv = v_t - v
        n = float(np.linalg.norm(dv))
        if n <= self.vel_deadband:
            return None
        dv = dv * min(1.0, self.dv_max / n)
        if picture.tracks and self.selector._max_pc(picture.tracks, dv) >= self.policy.threshold:
            return None
        return dv


def make_rule_based(kind: str = "industry", **kw: Any) -> RuleBasedAgent:
    """kind: 'industry' (1e-4) or 'conservative' (1e-5)."""
    thr = {"industry": INDUSTRY_THRESHOLD, "conservative": CONSERVATIVE_THRESHOLD}[kind]
    agent = RuleBasedAgent(thr, **kw)
    agent.name = f"rule_based_{kind}"
    return agent
