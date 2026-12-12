"""Short-encounter Gaussian Pc in the plane normal to relative velocity.

    https://www.nasa.gov/cara/step-2-close-approach-risk-assessment/

Constant relative velocity and Gaussian errors are modelling assumptions. This is
a project simulation utility, with no claim of operational orbit certification.
"""
from dataclasses import asdict, dataclass
from math import erfc, pi, sqrt

import numpy as np


def _vector(value):
    a = np.asarray(value, float)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError("Expected a finite 3-vector")
    return a


def closest_approach(rel_pos, rel_vel):
    """Signed TCA [s] and straight-line miss [m]; stationary case uses t=0."""
    p, v = _vector(rel_pos), _vector(rel_vel)
    vv = float(v @ v)
    t = -float(p @ v) / vv if vv > 1e-18 else 0.0
    return t, float(np.linalg.norm(p + v * t))


# Fixed deterministic quadrature, independent of the simulation RNG.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(96)


def gaussian_disk_probability(mean, covariance, radius):
    """Integrate a bivariate Gaussian over a disk centred at the origin.

    Rotate into covariance eigenvectors (the disk is rotation-invariant), then
    integrate one Gaussian density times the other dimension's CDF interval.
    The integration interval is restricted to +/-10 sigma for narrow densities.
    """
    mu, cov = np.asarray(mean, float), np.asarray(covariance, float)
    if mu.shape != (2,) or cov.shape != (2, 2) or not np.all(np.isfinite(mu)) or not np.all(np.isfinite(cov)):
        raise ValueError("Expected a finite 2-D mean and 2x2 covariance")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Combined hard-body radius must be positive")
    if not np.allclose(cov, cov.T, atol=1e-10):
        raise ValueError("Covariance must be symmetric")
    values, axes = np.linalg.eigh(cov)
    if np.min(values) < -1e-10:
        raise ValueError("Covariance must be positive semidefinite")
    # Resolve singular inputs with an explicit tiny uncertainty floor.
    sx, sy = np.sqrt(np.maximum(values, 1e-12))
    mx, my = axes.T @ mu
    lo, hi = max(-radius, mx - 10 * sx), min(radius, mx + 10 * sx)
    if lo >= hi:
        return 0.0
    # Sine substitution removes the square-root endpoint at the disk boundary.
    a, b = np.arcsin(np.clip([lo / radius, hi / radius], -1, 1))
    theta = (a + b) / 2 + (b - a) / 2 * _NODES
    x = radius * np.sin(theta)
    y = radius * np.cos(theta)
    lower = (-y - my) / (sy * sqrt(2))
    upper = (y - my) / (sy * sqrt(2))
    # erfc is more stable than 1+erf when the probability is in a tail.
    cdf_interval = np.fromiter((0.5 * (erfc(l) - erfc(u)) for l, u in zip(lower, upper)), float)
    density = np.exp(-0.5 * ((x - mx) / sx) ** 2) / (sqrt(2 * pi) * sx)
    integral = (b - a) / 2 * np.dot(_WEIGHTS, density * cdf_interval * radius * np.cos(theta))
    return float(np.clip(integral, 0, 1))


@dataclass(frozen=True)
class ThreatAssessment:
    tca: float
    miss_distance: float
    collision_probability: float

    def is_valid(self):
        return (all(np.isfinite(v) for v in (self.tca, self.miss_distance, self.collision_probability))
                and self.miss_distance >= 0 and 0 <= self.collision_probability <= 1)


class CollisionPredictor:
    """assess(p, v, sigma_pos) matches Member 3's predictor protocol.

    For real Kalman output, pass covariance=track.cov (6x6); it is propagated
    to TCA using [I, tI] and projected onto the encounter plane. A 3x3 input
    means position covariance at the current time, plus assumed velocity noise.
    Covariance is relative to an exactly-known satellite in this simulation.
    """

    def __init__(self, hard_body_radius=5.5, sigma_vel=0.1, horizon_s=60.0):
        if not np.isfinite(hard_body_radius) or hard_body_radius <= 0:
            raise ValueError("hard_body_radius must be finite and positive")
        if not np.isfinite(sigma_vel) or sigma_vel < 0 or not np.isfinite(horizon_s) or horizon_s <= 0:
            raise ValueError("Invalid velocity uncertainty or prediction horizon")
        self.radius, self.sigma_vel, self.horizon_s = hard_body_radius, sigma_vel, horizon_s

    def assess(self, rel_pos, rel_vel, sigma_pos=5.0, *, covariance=None):
        p, v = _vector(rel_pos), _vector(rel_vel)
        t, miss = closest_approach(p, v)
        speed = float(np.linalg.norm(v))
        if speed <= 1e-9:
            raise ValueError("2-D encounter Pc needs nonzero relative velocity")
        if not np.isfinite(sigma_pos) or sigma_pos < 0:
            raise ValueError("sigma_pos must be finite and nonnegative")
        if t < 0 or t > self.horizon_s:
            return ThreatAssessment(t, miss, 0.0)
        if covariance is None:
            cov = np.diag([sigma_pos ** 2] * 3 + [self.sigma_vel ** 2] * 3)
        else:
            cov = np.asarray(covariance, float)
            if cov.shape not in ((3, 3), (6, 6)) or not np.all(np.isfinite(cov)):
                raise ValueError("covariance must be a finite 3x3 or 6x6 matrix")
            if not np.allclose(cov, cov.T, atol=1e-10) or np.linalg.eigvalsh(cov).min() < -1e-10:
                raise ValueError("covariance must be symmetric positive semidefinite")
            if cov.shape == (3, 3):
                full = np.diag([0.0] * 3 + [self.sigma_vel ** 2] * 3)
                full[:3, :3] = cov
                cov = full
        propagation = np.hstack((np.eye(3), t * np.eye(3)))
        position_cov = propagation @ cov @ propagation.T
        normal = v / speed
        reference = np.eye(3)[np.argmin(np.abs(normal))]
        u = np.cross(normal, reference)
        u /= np.linalg.norm(u)
        plane = np.vstack((u, np.cross(normal, u)))
        pc = gaussian_disk_probability(plane @ (p + v * t), plane @ position_cov @ plane.T, self.radius)
        return ThreatAssessment(t, miss, pc)

    def as_dict(self, rel_pos, rel_vel, sigma_pos=5.0, *, covariance=None):
        """For Member 3's CallablePredictorAdapter; returns its expected keys."""
        return asdict(self.assess(rel_pos, rel_vel, sigma_pos, covariance=covariance))
