"""Noisy pulse sensor; positions/velocities stay in Member 1's Hill frame."""
from dataclasses import dataclass

import numpy as np

from env.interfaces import Detection


@dataclass(frozen=True)
class SensorConfig:
    range_m: float = 800_000.0
    fov_deg: float = 360.0  # full cone angle; 360 gives omnidirectional sensing
    boresight: tuple = (1.0, 0.0, 0.0)  # fixed Hill-frame direction (no attitude model yet)
    reference_range_m: float = 200_000.0
    reference_radius_m: float = 0.01
    reference_probability: float = 0.9
    position_noise_m: float = 5.0
    velocity_noise_mps: float = 0.1
    pulse_energy_j: float = 10.0

    def __post_init__(self):
        positive = (self.range_m, self.reference_range_m, self.reference_radius_m)
        nonnegative = (self.position_noise_m, self.velocity_noise_mps, self.pulse_energy_j)
        if any(not np.isfinite(x) or x <= 0 for x in positive):
            raise ValueError("Sensor ranges and reference radius must be finite and positive")
        if any(not np.isfinite(x) or x < 0 for x in nonnegative):
            raise ValueError("Noise and energy must be finite and nonnegative")
        if not 0 < self.fov_deg <= 360 or not 0 <= self.reference_probability <= 1:
            raise ValueError("Invalid field of view or reference probability")
        axis = np.asarray(self.boresight, float)
        if axis.shape != (3,) or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) == 0:
            raise ValueError("boresight must be a finite nonzero 3-vector")


class ActiveSensor:
    """Simplified radar: signal ~ radius^2 / distance^4; Pd = 1 - exp(-signal).

    Reference probability calibrates the signal at the reference size and range.
    This is a configurable simulation model, not a calibrated hardware radar.
    Only scan() consumes energy; the environment calls it only for a pulse.
    """

    def __init__(self, config=None, *, rng=None):
        self.config = config or SensorConfig()
        # Optional independent stream for integration; otherwise honour scan's RNG.
        self.rng = rng
        axis = np.asarray(self.config.boresight, float)
        self.axis = axis / np.linalg.norm(axis)
        self.reset()

    def reset(self):
        self.pulses = 0
        self.energy_j = 0.0
        self.last_energy_j = 0.0

    def detection_probability(self, distance_m, radius_m):
        c = self.config
        if not np.isfinite(distance_m) or distance_m < 0 or not np.isfinite(radius_m) or radius_m < 0:
            raise ValueError("Distance and radius must be finite and nonnegative")
        if distance_m > c.range_m or radius_m == 0 or c.reference_probability == 0:
            return 0.0
        if c.reference_probability == 1:
            return 1.0
        strength = (-np.log1p(-c.reference_probability)
                    * (radius_m / c.reference_radius_m) ** 2
                    * (c.reference_range_m / max(distance_m, 1.0)) ** 4)
        return float(-np.expm1(-strength))

    def scan(self, sat, threats, rng):
        c = self.config
        rng = self.rng if self.rng is not None else rng
        self.pulses += 1
        self.last_energy_j = c.pulse_energy_j
        self.energy_j += c.pulse_energy_j
        detections = []
        for threat in threats:
            relative = threat.pos - np.asarray(sat)[:3]
            distance = float(np.linalg.norm(relative))
            if c.fov_deg < 360 and distance > 0:
                cosine = float(relative @ self.axis) / distance
                if cosine < np.cos(np.radians(c.fov_deg / 2)):
                    continue
            if rng.random() < self.detection_probability(distance, threat.radius):
                detections.append(Detection(
                    threat.id,
                    threat.pos + rng.normal(0, c.position_noise_m, 3),
                    threat.vel + rng.normal(0, c.velocity_noise_mps, 3),
                ))
        return detections
