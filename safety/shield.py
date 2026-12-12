"""Track-only action shield with explicit best-effort reporting."""
from itertools import product

import numpy as np

from env.dynamics import burn, cw_stm
from .collision import CollisionPredictor


class SafetyShield:
    """Keep a safe proposal; otherwise search a deterministic set of burns.

    Inputs are only estimated tracks and satellite state, never true threats.
    A finite search and unseen threats preclude a universal safety guarantee.
    ``last_status`` distinguishes safe intervention from best effort/no fuel.
    Supply orbital_mean_motion and dt for the CW geometry guard; Member2Env
    supplies both from the shared environment configuration.
    """

    def __init__(self, predictor=None, threshold=1e-4, max_dv_per_step=1.0,
                 dry_mass_kg=100.0, isp_s=220.0, dv_levels=(0.25, 0.5, 1.0),
                 orbital_mean_motion=None, dt=1.0):
        if not np.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError("threshold must be between zero and one")
        if any(not np.isfinite(x) or x <= 0 for x in (max_dv_per_step, dry_mass_kg, isp_s)):
            raise ValueError("Burn parameters must be finite and positive")
        if any(not np.isfinite(x) or x <= 0 or x > 1 for x in dv_levels):
            raise ValueError("dv_levels are fractions in (0, 1]")
        self.predictor = predictor or CollisionPredictor()
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if orbital_mean_motion is not None and (not np.isfinite(orbital_mean_motion) or orbital_mean_motion <= 0):
            raise ValueError("orbital_mean_motion must be finite and positive")
        self.orbital_mean_motion = orbital_mean_motion
        self._times = np.arange(0.0, self.predictor.horizon_s, dt)
        self._times = np.append(self._times, self.predictor.horizon_s)
        self._position_stm = (np.array([cw_stm(orbital_mean_motion, t)[:3, :] for t in self._times])
                              if orbital_mean_motion is not None else None)
        self.threshold, self.max_dv = threshold, max_dv_per_step
        self.dry_mass, self.isp = dry_mass_kg, isp_s
        self.levels = tuple(sorted(set(dv_levels)))
        directions = np.array([d for d in product((-1.0, 0.0, 1.0), repeat=3) if any(d)])
        # The environment clips each axis, so diagonals can use the full box.
        self.directions = directions / np.max(np.abs(directions), axis=1)[:, None]
        self.reset()

    def reset(self):
        self.interventions = 0
        self.last_status = "idle"
        self.last_risk_before = self.last_risk_after = 0.0

    def _delivered_dv(self, command, fuel):
        dv = np.asarray(command) * self.max_dv
        mag = float(np.linalg.norm(dv))
        if mag == 0 or fuel <= 0:
            return np.zeros(3)
        got, _ = burn(mag, self.dry_mass, fuel, self.isp)
        return dv * (got / mag)

    def _assessment(self, state, command):
        sat = np.asarray(state["sat"], float)
        dv = self._delivered_dv(command, state["fuel"])
        satellite_path = None
        if self._position_stm is not None:
            after_burn = sat.copy()
            after_burn[3:] += dv
            satellite_path = self._position_stm @ after_burn
        worst = 0.0
        closest = float("inf")
        for track in state["tracks"]:
            p, v = track.pos - sat[:3], track.vel - sat[3:] - dv
            # This short-encounter model cannot assign Pc at zero relative speed.
            # Treat an unsupported estimate as unresolved risk, not a safe action.
            try:
                assessment = self.predictor.assess(p, v, covariance=track.cov)
                risk = assessment.collision_probability
                if 0 <= assessment.tca <= self.predictor.horizon_s:
                    closest = min(closest, assessment.miss_distance)
                # Mean hard-body overlap is unsafe even under probability dilution.
                if 0 <= assessment.tca <= self.predictor.horizon_s and assessment.miss_distance <= self.predictor.radius:
                    risk = 1.0
            except (ValueError, np.linalg.LinAlgError):
                risk = 1.0
            if satellite_path is not None:
                # Independent nominal geometry guard using the same CW motion
                # and per-step swept segments as Member 1's collision checker.
                relative = track.pos + self._times[:, None] * track.vel - satellite_path
                r0, delta = relative[:-1], np.diff(relative, axis=0)
                square = np.einsum('ij,ij->i', delta, delta)
                numerator = -np.einsum('ij,ij->i', r0, delta)
                fraction = np.clip(np.divide(numerator, square, out=np.zeros_like(square),
                                             where=square > 0), 0, 1)
                cw_miss = float(np.linalg.norm(r0 + fraction[:, None] * delta, axis=1).min())
                closest = min(closest, cw_miss)
                if cw_miss <= self.predictor.radius:
                    risk = 1.0
            worst = max(worst, risk)
        return worst, closest

    def _risk(self, state, command):
        return self._assessment(state, command)[0]

    def filter(self, state, action):
        proposal = np.asarray(action, float)
        if proposal.shape != (4,) or not np.all(np.isfinite(proposal)):
            raise ValueError("Expected a finite four-component action")
        proposal = np.clip(proposal, -1, 1).copy()
        before, before_miss = self._assessment(state, proposal[:3])
        self.last_risk_before = self.last_risk_after = before
        self.last_status = "safe" if before <= self.threshold else "unresolved"
        if before <= self.threshold:
            return proposal
        if state["fuel"] <= 0:
            self.last_status = "no_fuel"
            return proposal
        candidates = [np.zeros(3)]
        candidates += [level * direction for level in self.levels for direction in self.directions]
        scored = []
        for i, a in enumerate(candidates):
            risk, miss = self._assessment(state, a)
            scored.append((risk, float(np.linalg.norm(a)), i, a, miss))
        feasible = [item for item in scored if item[0] <= self.threshold]
        if feasible:
            risk, _, _, selected, _ = min(feasible, key=lambda item: (item[1], item[0], item[2]))
            self.last_status = "overridden_safe"
        else:
            risk, _, _, selected, miss = min(scored, key=lambda item: (item[0], -item[4], item[1], item[2]))
            if risk > before or (risk == before and miss <= before_miss + 1e-6):
                self.last_status = "unresolved"
                return proposal
            self.last_status = "best_effort"
        output = proposal.copy()
        output[:3] = selected  # preserve the policy's pulse command
        self.last_risk_after = risk
        if not np.allclose(output, proposal):
            self.interventions += 1
        return output
