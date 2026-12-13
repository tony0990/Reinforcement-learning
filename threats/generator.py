import numpy as np

from env.interfaces import Threat


def _unit(rng, n=1):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _power_law(rng, lo, hi, alpha):
    """Sizes with N(>d) ~ d^-alpha between lo and hi (inverse-CDF sampling)."""
    u = rng.random()
    return (lo ** -alpha - u * (lo ** -alpha - hi ** -alpha)) ** (-1 / alpha)


class ThreatGenerator:
    """Debris (7-15 km/s) and meteoroids (11-72 km/s) arriving from random directions.

    Every object is aimed at where the satellite will be after `warning_time_s` seconds, so the
    agent always gets the same reaction time whatever the speed, and dodging really moves it out
    of the way (threats follow the satellite, not the orbit's origin). A share `attack_fraction`
    is on a direct collision course (miss < attack_miss_m); the rest pass at a Gaussian miss
    distance, the near-misses an agent should learn to ignore. Some episodes are meteor showers:
    many objects from one direction."""

    def __init__(self, cfg: dict, dt: float):
        self.cfg, self.dt, self._next_id = cfg, dt, 0
        self.shower_dir = None

    def reset(self, rng):
        c = self.cfg
        self.shower_dir = _unit(rng)[0] if rng.random() < c["shower_prob"] else None

    def spawn(self, t, rng, sat=None):
        c = self.cfg
        rate = c["rate_per_step"] * (c["shower_rate_mult"] if self.shower_dir is not None else 1)
        return [self._one(t, rng, sat) for _ in range(rng.poisson(rate))]

    def _one(self, t, rng, sat):
        c = self.cfg
        if self.shower_dir is not None:
            u = self.shower_dir + np.tan(np.radians(c["shower_cone_deg"])) * _unit(rng)[0]
            u /= np.linalg.norm(u)
            kind = "meteoroid"
        else:
            u = _unit(rng)[0]
            kind = "meteoroid" if rng.random() < c["meteoroid_fraction"] else "debris"
        if kind == "debris":
            lo, hi = c["debris_speed_kms"]
            speed = rng.uniform(lo, hi) * 1e3
            radius = _power_law(rng, *c.get("debris_radius_m", (0.005, 0.5)), 2.6)
        else:
            lo, hi = c["meteoroid_speed_kms"]
            speed = (lo + (hi - lo) * rng.beta(2, 5)) * 1e3   # most meteoroids are slow-ish
            radius = _power_law(rng, *c.get("meteoroid_radius_m", (0.0005, 0.005)), 2.6)
        warn = c["warning_time_s"]
        # shortcut: straight-line guess of the satellite's position; fine over a few seconds of CW drift
        target = np.zeros(3) if sat is None else sat[:3] + sat[3:] * warn
        attack = rng.random() < c["attack_fraction"]
        miss = rng.uniform(0, c["attack_miss_m"]) if attack else abs(rng.normal(0, c["miss_sigma_m"]))
        perp = np.cross(u, _unit(rng)[0])
        perp /= np.linalg.norm(perp)
        self._next_id += 1
        return Threat(self._next_id, kind, target + u * speed * warn + perp * miss, -u * speed, radius, t, attack)
