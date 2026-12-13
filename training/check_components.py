"""Contract check for the modules that plug into OrbitEnv (Member 4).

An adapter alone proves nothing, so this runs the real components against the interface contract
(env/interfaces.py) and the real environment, and prints PASS / FAIL / WARN for every point:

  python -m training.check_components --reward member3
  python -m training.check_components --reward member3 \\
      --sensor sensing.sensor:ActiveSensor --sensor-kwargs '{"range_m": 800000}' \\
      --tracker tracking.kalman:KalmanTracker --tracker-kwargs '{"dt": 1.0}' \\
      --shield safety.shield:SafetyShield

Exit code 1 if anything FAILs. No torch needed.
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from dataclasses import asdict

import numpy as np

from training.components import build_env, describe, find_member3
from training.curriculum import CurriculumWrapper, load_stages

CONFIGS = ("configs/default.yaml", "configs/easy.yaml", "configs/attack.yaml")
INFO_KEYS = {"dv", "fuel_left", "min_miss", "collision", "pulses"}


class Report:
    def __init__(self, verbose=True):
        self.rows, self.verbose = [], verbose

    def add(self, status, name, detail=""):
        self.rows.append((status, name, detail))
        if self.verbose:
            print(f"{status:5s} {name}" + (f"  - {detail}" if detail else ""))

    def check(self, name, fn):
        try:
            detail = fn()
            self.add("PASS", name, detail or "")
        except AssertionError as e:
            self.add("FAIL", name, str(e))
        except Exception as e:                                  # a crash is a failure too
            self.add("FAIL", name, f"{type(e).__name__}: {e}")

    @property
    def failed(self):
        return [r for r in self.rows if r[0] == "FAIL"]


def _forced_threat(env):
    """A threat that reaches the satellite in a few steps (used to produce detections / a collision)."""
    from env.interfaces import Threat
    return Threat(10_000, "debris", np.array([0, 9000.0, 0]), np.array([0, -9000.0, 0]), 0.3)


def check_reward(env, rep):
    fn = env.reward_fn

    def signature():
        params = [p for p in inspect.signature(fn).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        assert len(params) >= 4, f"reward must accept (prev, action, state, info); takes {len(params)} positional args"
    rep.check("reward: signature (prev, action, state, info)", signature)

    def finite_and_collision_is_worst():
        env.reset(seed=0)
        rs = []
        for _ in range(60):
            rs.append(env.step(env.action_space.sample())[1])
            assert np.isfinite(rs[-1]), f"non-finite reward {rs[-1]}"
        env.reset(seed=1)
        env.threats.append(_forced_threat(env))
        r = None
        for _ in range(3):
            _, r, term, _, info = env.step(np.zeros(4))
            if term:
                break
        assert info["collision"], "test setup: the forced threat did not hit"
        assert r < np.median(rs), f"collision reward {r:.2f} is not below a normal step ({np.median(rs):.3f})"
        return f"collision step = {r:.1f}, typical step = {np.median(rs):.3f}"
    rep.check("reward: finite every step, collision is the worst step", finite_and_collision_is_worst)

    cfg = getattr(fn, "cfg", None)
    if cfg is not None and hasattr(cfg, "horizon_t"):        # Member 3's RewardConfig
        def config_matches_env():
            c = env.cfg
            assert cfg.horizon_t == c["max_steps"] * c["dt"], f"horizon_t {cfg.horizon_t} != max_steps*dt"
            assert cfg.d_hard == c["sat_radius_m"], f"d_hard {cfg.d_hard} != sat_radius_m {c['sat_radius_m']}"
            assert cfg.d_safe == c["safety_ellipsoid_m"][0], "d_safe != safety_ellipsoid_m[0]"
            assert cfg.pos_key == "sat" and cfg.pulse_source == "action", "not the OrbitEnv preset"
            return f"horizon_t={cfg.horizon_t}, d_hard={cfg.d_hard}, d_safe={cfg.d_safe}"
        rep.check("reward: RewardConfig.for_orbit_env matches this env's config", config_matches_env)


def check_sensor(env, rep):
    def scan_contract():
        env.reset(seed=0)
        env.threats.append(_forced_threat(env))
        rng = np.random.default_rng(0)
        assert env.sensor.scan(env.sat, [], rng) == [] or len(env.sensor.scan(env.sat, [], rng)) == 0, "scan() of no threats must be empty"
        dets = env.sensor.scan(env.sat, env.threats, rng)
        assert isinstance(dets, list), f"scan() must return list[Detection], got {type(dets).__name__}"
        for d in dets:
            assert hasattr(d, "threat_id") and np.shape(d.pos) == (3,) and np.shape(d.vel) == (3,), "Detection needs threat_id, pos(3,), vel(3,)"
        return f"{len(dets)} detection(s) of {len(env.threats)} threat(s)"
    rep.check("sensor: scan(sat, threats, rng) -> list[Detection]", scan_contract)
    if hasattr(env.sensor, "set_noise_scale") or hasattr(env.sensor, "noise_scale"):
        rep.add("PASS", "sensor: curriculum noise hook (set_noise_scale / noise_scale)")
    else:
        rep.add("WARN", "sensor: curriculum noise hook", "none found, so the curriculum's sensor_noise has no effect")


def check_tracker(env, rep):
    tr = env._tracker_arg
    if tr is None:
        rep.add("WARN", "tracker: using the stub HoldTracker (a new one is built every episode)")
        return

    def update_contract():
        env.reset(seed=0)
        env.threats.append(_forced_threat(env))
        dets = env.sensor.scan(env.sat, env.threats, np.random.default_rng(0))
        assert isinstance(tr.update([]), list), "update([]) must return a list"
        tracks = tr.update(dets)
        assert isinstance(tracks, list)
        for t in tracks:
            assert hasattr(t, "id") and np.shape(t.pos) == (3,) and np.shape(t.vel) == (3,), "Track needs id, pos(3,), vel(3,)"
        return f"{len(tracks)} track(s)"
    rep.check("tracker: update(detections) -> list[Track]", update_contract)

    def reset_supported():
        assert callable(getattr(tr, "reset", None)), ("no reset(): OrbitEnv reuses this same instance every episode, "
                                                      "so tracks leak from one episode into the next")
        tr.reset()
        assert len(tr.update([])) == 0, "tracks survive reset()"
    rep.check("tracker: reset() clears state between episodes", reset_supported)


def check_shield(env, rep):
    def filter_contract():
        env.reset(seed=0)
        state = env._state()
        for a in (np.zeros(4), np.ones(4), -np.ones(4), np.array([0.3, -0.2, 0.1, 1.0])):
            a0 = a.copy()
            out = np.asarray(env.shield.filter(state, a))
            assert out.shape == (4,) and np.all(np.isfinite(out)), f"filter() must return a finite (4,) action, got {out.shape}"
            assert np.all(np.abs(out) <= 1 + 1e-9), "filter() output outside [-1, 1]"
            assert np.array_equal(a, a0), "filter() modified the action it was given"
        return "state keys: " + ", ".join(sorted(state))
    rep.check("shield: filter(state, action) -> action (4,) in [-1, 1]", filter_contract)


def check_whole_env(comps, rep):
    for cfg in CONFIGS:
        def episode(cfg=cfg):
            env = build_env(cfg, comps)
            obs, info = env.reset(seed=3)
            for _ in range(250):
                obs, r, term, trunc, info = env.step(env.action_space.sample())
                assert env.observation_space.contains(obs) and np.all(np.isfinite(obs)), "bad observation"
                assert set(info) == INFO_KEYS, f"info keys {sorted(info)}"
                if term or trunc:
                    obs, info = env.reset()
            env.close()
        rep.check(f"whole env, random actions: {cfg}", episode)

    def curriculum_stages():
        stages, _ = load_stages()
        env = CurriculumWrapper(build_env("configs/default.yaml", comps))
        for st in stages:
            env.set_stage(asdict(st))
            env.reset(seed=1)
            for _ in range(80):
                env.step(env.action_space.sample())
        return f"{len(stages)} stages applied and stepped"
    rep.check("curriculum stages with these components", curriculum_stages)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reward", default="member3")
    ap.add_argument("--sensor"); ap.add_argument("--tracker"); ap.add_argument("--shield")
    for k in ("reward", "sensor", "tracker", "shield"):
        ap.add_argument(f"--{k}-kwargs", type=json.loads, default=None, metavar="JSON")
    ap.add_argument("--extra-path", action="append", default=[])
    args = ap.parse_args(argv)
    extra = list(args.extra_path)
    if args.reward == "member3":
        found = find_member3()
        if found:
            extra.append(found)
    comps = {k: getattr(args, k.replace("-", "_")) for k in
             ("reward", "reward_kwargs", "sensor", "sensor_kwargs", "tracker", "tracker_kwargs",
              "shield", "shield_kwargs")}
    comps["extra_path"] = extra

    rep = Report()
    env = build_env("configs/default.yaml", comps)
    print("plugged in:\n  " + "\n  ".join(describe(env)) + "\n")
    check_reward(env, rep)
    check_sensor(env, rep)
    check_tracker(env, rep)
    if args.shield:
        check_shield(env, rep)
    else:
        rep.add("WARN", "shield: using IdentityShield (no safety shield plugged in)")
    check_whole_env(comps, rep)
    n = len(rep.failed)
    print(f"\n{len(rep.rows) - n} passed/warned, {n} FAILED")
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main())
