import numpy as np

MU = 3.986004418e14   # m^3/s^2
R_EARTH = 6_378_137.0  # m
G0 = 9.80665


def mean_motion(altitude_m: float) -> float:
    return np.sqrt(MU / (R_EARTH + altitude_m) ** 3)


def cw_stm(n: float, dt: float) -> np.ndarray:
    """Clohessy-Wiltshire state transition matrix for [x, y, z, vx, vy, vz] (x radial, y along-track)."""
    s, c = np.sin(n * dt), np.cos(n * dt)
    return np.array([
        [4 - 3 * c, 0, 0, s / n, 2 * (1 - c) / n, 0],
        [6 * (s - n * dt), 1, 0, -2 * (1 - c) / n, (4 * s - 3 * n * dt) / n, 0],
        [0, 0, c, 0, 0, s / n],
        [3 * n * s, 0, 0, c, 2 * s, 0],
        [-6 * n * (1 - c), 0, 0, -2 * s, 4 * c - 3, 0],
        [0, 0, -n * s, 0, 0, c],
    ])


def burn(dv: float, dry_kg: float, fuel_kg: float, isp_s: float) -> tuple[float, float]:
    """Tsiolkovsky: returns (dv actually delivered, fuel left). Clips the burn when fuel runs out."""
    ve = isp_s * G0
    dv = min(dv, ve * np.log((dry_kg + fuel_kg) / dry_kg))
    m0 = dry_kg + fuel_kg
    return dv, fuel_kg - m0 * (1 - np.exp(-dv / ve))


def swept_miss(rel0: np.ndarray, rel1: np.ndarray) -> float:
    """Closest distance to the origin on the segment rel0 -> rel1 (relative motion over one step)."""
    d = rel1 - rel0
    dd = d @ d
    u = 0.0 if dd == 0 else np.clip(-(rel0 @ d) / dd, 0.0, 1.0)
    return float(np.linalg.norm(rel0 + u * d))
