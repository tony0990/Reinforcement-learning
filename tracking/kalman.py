"""Constant-velocity Kalman tracks with known-ID association from the simulator."""
from dataclasses import dataclass

import numpy as np

from env.interfaces import Track


@dataclass(frozen=True)
class TrackerConfig:
    dt: float = 1.0
    position_noise_m: float = 5.0
    velocity_noise_mps: float = 0.1
    acceleration_noise_mps2: float = 0.01
    max_coast_steps: int = 30
    innovation_gate: float = 36.0  # squared Mahalanobis distance, six-dimensional measurement

    def __post_init__(self):
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive")
        noise = (self.position_noise_m, self.velocity_noise_mps, self.acceleration_noise_mps2)
        if any(not np.isfinite(x) or x < 0 for x in noise):
            raise ValueError("Noise must be finite and nonnegative")
        if self.max_coast_steps < 0 or int(self.max_coast_steps) != self.max_coast_steps:
            raise ValueError("max_coast_steps must be a nonnegative integer")
        if not np.isfinite(self.innovation_gate) or self.innovation_gate <= 0:
            raise ValueError("innovation_gate must be finite and positive")


class KalmanTracker:
    """State/covariance ordering: [x,y,z,vx,vy,vz], in m and m/s.

    update() must be called once per environment step, even without a pulse.
    Missing measurements trigger prediction only; tracks expire by elapsed steps.
    Threat IDs are supplied by Member 1, so data association is idealised.
    """

    def __init__(self, config=None):
        self.config = c = config or TrackerConfig()
        self.F = np.eye(6)
        self.F[:3, 3:] = np.eye(3) * c.dt
        g = np.vstack((np.eye(3) * (0.5 * c.dt ** 2), np.eye(3) * c.dt))
        self.Q = c.acceleration_noise_mps2 ** 2 * (g @ g.T)
        self.R = np.diag([max(c.position_noise_m ** 2, 1e-12)] * 3
                         + [max(c.velocity_noise_mps ** 2, 1e-12)] * 3)
        self.reset()

    def reset(self):
        self._tracks = {}
        self.rejected_measurements = 0

    def update(self, detections):
        for ident, (x, p, age) in list(self._tracks.items()):
            self._tracks[ident] = (self.F @ x, self.F @ p @ self.F.T + self.Q, age + 1)
        seen = set()
        for d in detections:
            if d.threat_id in seen:
                raise ValueError("Duplicate threat ID in one update")
            seen.add(d.threat_id)
            pos, vel = np.asarray(d.pos, float), np.asarray(d.vel, float)
            if (pos.shape != (3,) or vel.shape != (3,)
                    or not np.all(np.isfinite(pos)) or not np.all(np.isfinite(vel))):
                raise ValueError("Detection position and velocity must be finite 3-vectors")
            z = np.concatenate((pos, vel))
            if d.threat_id not in self._tracks:
                self._tracks[d.threat_id] = (z.copy(), self.R.copy(), 0)
                continue
            x, p, age = self._tracks[d.threat_id]
            residual = z - x
            s = p + self.R
            if float(residual @ np.linalg.solve(s, residual)) > self.config.innovation_gate:
                self.rejected_measurements += 1
                continue
            k = np.linalg.solve(s, p.T).T
            x = x + k @ residual
            # Joseph form protects symmetry and positive semidefiniteness.
            ik = np.eye(6) - k
            p = ik @ p @ ik.T + k @ self.R @ k.T
            self._tracks[d.threat_id] = (x, (p + p.T) * 0.5, 0)
        self._tracks = {i: item for i, item in self._tracks.items()
                        if item[2] <= self.config.max_coast_steps}
        return [Track(i, x[:3].copy(), x[3:].copy(), p.copy())
                for i, (x, p, _) in sorted(self._tracks.items())]
