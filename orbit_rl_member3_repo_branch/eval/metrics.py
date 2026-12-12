"""Metric definitions and statistics for the six required evaluation metrics.

Definitions (E = set of evaluation episodes):
 1. survival_rate            = fraction of episodes that reach the horizon without collision (early end without collision, e.g. slot lost, = not completed)
 2. collisions_per_1000      = 1000 * sum_e collisions_e / sum_e threats_e          (NaN if no threats)
 3. total_dv                 = sum_e sum_t dv_{e,t}   [m/s]  (also mean/std per episode)
 4. miss_distance            = distribution of realised closest-approach distances, one per threat whose
                               closest approach occurred (pooled over episodes) [m]
 5. unnecessary_maneuver_rate= unnecessary burns / all burns   (NaN if no burns); see UnnecessaryCriterion
 6. pulses                   = total sensing pulses and mean per episode
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

METRIC_KEYS = ("survival_rate", "collisions_per_1000_threats", "total_dv", "miss_distance",
               "unnecessary_maneuver_rate", "pulses")


@dataclass
class UnnecessaryCriterion:
    """Operational definition of an *unnecessary* manoeuvre.

    A step is a manoeuvre if dv > ``dv_eps`` [m/s].  It is *justified* iff, just before the burn, the
    ground-truth coasting trajectory predicted a closest approach with miss distance < ``risk_miss`` [m]
    within ``truth_horizon`` seconds (environment-provided ``info['truth_min_miss_coast']``).
    Otherwise it is *unnecessary*.  This uses ground truth (which an agent cannot see), so the metric
    judges decisions against what actually threatened the satellite, not against the agent's belief.

    Fallback when the env does not expose ``truth_min_miss_coast``: the previous step's
    ``info['min_miss']`` is used and ``source`` is reported as 'prev_min_miss'.
    """
    dv_eps: float = 1e-3
    risk_miss: float = 100.0       # m  (~6.7x hard-body radius; ~3 sigma of typical tracking error + buffer)
    key: str = "truth_min_miss_coast"

    def classify(self, info: Dict[str, Any], prev_info: Optional[Dict[str, Any]]) -> Tuple[bool, bool, str]:
        """Return (is_maneuver, is_unnecessary, source)."""
        dv = info.get("dv", 0.0)
        if not (isinstance(dv, (int, float)) and math.isfinite(dv)) or dv <= self.dv_eps:
            return False, False, "n/a"
        if self.key in info:
            risk, src = info[self.key], "truth"
        elif prev_info is not None and "min_miss" in prev_info:
            risk, src = prev_info["min_miss"], "prev_min_miss"
        else:
            return True, False, "unavailable"      # cannot judge -> counted as a manoeuvre, not as unnecessary
        justified = isinstance(risk, (int, float)) and math.isfinite(risk) and risk < self.risk_miss
        return True, (not justified), src


@dataclass
class EpisodeRecord:
    agent: str
    seed: int
    steps: int
    survived: bool
    collisions: int
    threats: int
    dv_total: float
    pulses: int
    maneuvers: int
    unnecessary: int
    miss_distances: List[float] = field(default_factory=list)
    ret: float = float("nan")
    components: Dict[str, float] = field(default_factory=dict)
    sensor_energy_j: float = 0.0
    shield_interventions: int = 0
    collision_tracking_status: str = "none"

    def row(self) -> Dict[str, Any]:
        d = asdict(self)
        md = np.asarray(self.miss_distances, float)
        d["n_miss_events"] = int(md.size)
        d["min_miss"] = float(md.min()) if md.size else float("nan")
        d.pop("miss_distances"); d.pop("components")
        for k, v in self.components.items():
            d[f"comp_{k}"] = v
        return d


# ------------------------------------------------------------------ statistics
def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def bootstrap_ci(values: Sequence[float], stat=np.mean, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 12345) -> Tuple[float, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (float("nan"), float("nan"))
    if v.size == 1:
        return (float(v[0]), float(v[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    s = np.array([stat(v[i]) for i in idx])
    return (float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2)))


def _safe_ratio(num: float, den: float, scale: float = 1.0) -> float:
    return scale * num / den if den > 0 else float("nan")


def _describe(x: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(x, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {k: float("nan") for k in ("n", "mean", "std", "median", "p5", "p25", "p75", "p95", "min", "max")} | {"n": 0}
    return dict(n=int(a.size), mean=float(a.mean()), std=float(a.std(ddof=1)) if a.size > 1 else 0.0,
                median=float(np.median(a)), p5=float(np.quantile(a, .05)), p25=float(np.quantile(a, .25)),
                p75=float(np.quantile(a, .75)), p95=float(np.quantile(a, .95)), min=float(a.min()), max=float(a.max()))


def aggregate(records: Sequence[EpisodeRecord], n_boot: int = 2000) -> Dict[str, Any]:
    """Compute all six required metrics (+ uncertainty) from per-episode records."""
    n = len(records)
    if n == 0:
        raise ValueError("no episode records")
    surv = np.array([r.survived for r in records], float)
    coll = np.array([r.collisions for r in records], float)
    thr = np.array([r.threats for r in records], float)
    dv = np.array([r.dv_total for r in records], float)
    pul = np.array([r.pulses for r in records], float)
    man = np.array([r.maneuvers for r in records], float)
    unn = np.array([r.unnecessary for r in records], float)
    miss = np.concatenate([np.asarray(r.miss_distances, float) for r in records]) if any(r.miss_distances for r in records) \
        else np.array([])

    k = int(surv.sum())
    out: Dict[str, Any] = {"n_episodes": n}
    out["survival_rate"] = dict(value=k / n, ci95=wilson_interval(k, n), n_survived=k)

    # ratio of sums with bootstrap over episodes
    def ratio_stat(idx):
        return _safe_ratio(coll[idx].sum(), thr[idx].sum(), 1000.0)
    c1000 = _safe_ratio(coll.sum(), thr.sum(), 1000.0)
    if thr.sum() > 0:
        rng = np.random.default_rng(12345)
        bs = np.array([ratio_stat(rng.integers(0, n, n)) for _ in range(n_boot)])
        bs = bs[np.isfinite(bs)]
        ci = (float(np.quantile(bs, .025)), float(np.quantile(bs, .975))) if bs.size else (float("nan"),) * 2
    else:
        ci = (float("nan"), float("nan"))
    out["collisions_per_1000_threats"] = dict(value=c1000, ci95=ci, collisions=int(coll.sum()), threats=int(thr.sum()))

    d = _describe(dv)
    out["total_dv"] = dict(total=float(dv.sum()), per_episode=d, ci95_mean=bootstrap_ci(dv, np.mean, n_boot))
    out["miss_distance"] = dict(**_describe(miss), n_threats_resolved=int(miss.size),
                                fraction_below_15m=float(np.mean(miss < 15.0)) if miss.size else float("nan"))
    ku = int(unn.sum()); km = int(man.sum())
    out["unnecessary_maneuver_rate"] = dict(value=_safe_ratio(ku, km), ci95=wilson_interval(ku, km),
                                            unnecessary=ku, maneuvers=km)
    out["pulses"] = dict(total=int(pul.sum()), per_episode=_describe(pul), ci95_mean=bootstrap_ci(pul, np.mean, n_boot))
    comps = sorted({c for r in records for c in r.components})
    out["reward_components_mean_per_episode"] = {c: float(np.mean([r.components.get(c, 0.0) for r in records])) for c in comps}
    rets = np.array([r.ret for r in records], float)
    out["return"] = _describe(rets)
    out["sensor_energy_j"] = _describe([r.sensor_energy_j for r in records])
    out["shield_interventions"] = _describe([r.shield_interventions for r in records])
    out["episode_steps"] = _describe([r.steps for r in records])
    out["collision_tracking_status"] = {key: sum(r.collision_tracking_status == key for r in records)
                                         for key in ("untracked", "tracked", "unknown")}
    return out
