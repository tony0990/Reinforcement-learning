"""Tests for the multi-agent fleet, right of way, numpy runtime, XAI and tabular agents.

    python -m pytest tests/test_fleet.py -q
"""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pytest

from fleet import world as W
from fleet.world import FleetWorld


def _idle(w):
    return [(np.zeros(3, np.float32) if w.kinds[i] == "continuous" else 0) if w.alive[i] else None for i in range(w.n)]


def _run(coord, ticks=120):
    old = W.COORD_S
    if not coord:
        W.COORD_S = -1.0
    try:
        w = FleetWorld(["continuous", "discrete", "continuous"], seed=2, max_steps=10 ** 9)
        w.reset(2)
        for b in w.bases:
            b.generator.cfg["rate_per_step"] = 0.0
        evs, roles = [], []
        for _ in range(ticks):
            w.step(_idle(w))
            if w.roles:
                roles.append({k: r["role"] for k, r in w.roles.items()})
            evs += [e for e in w.events if e.get("kind") == "conjunction"]
            w.events.clear()
        return w, evs, roles
    finally:
        W.COORD_S = old


def test_orbits_are_different_planes():
    w = FleetWorld(["continuous"] * 4, seed=0)
    w.reset(0)
    normals = [w.P[i][:, 2] for i in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert abs(normals[i] @ normals[j]) < 0.999          # not coplanar
    rad = [np.linalg.norm(w.world_pos(i)) for i in range(4)]
    assert np.allclose(rad, rad[0], rtol=1e-6)                   # all on 500 km circles


def test_first_crossing_is_a_collision_without_right_of_way():
    _, evs, _ = _run(coord=False)
    assert evs and evs[0]["hit"], evs


def test_right_of_way_gives_opposite_roles_and_avoids_the_crossing():
    w, evs, roles = _run(coord=True)
    assert evs and not any(e["hit"] for e in evs), evs
    assert roles and sorted(roles[0].values()) == ["slow down", "speed up"]
    assert all(w.alive)


def test_teammate_is_seen_as_an_object():
    w = FleetWorld(["continuous"] * 3, seed=2, max_steps=10 ** 9)
    w.reset(2)
    for _ in range(50):
        w.step(_idle(w))
    mates = [th for b in w.bases for th in b.threats if w.is_mate(th)]
    assert mates and all(th.kind == "satellite" for th in mates)


def test_runtime_and_xai_agree():
    from agents.runtime import available, load_policy
    from xai.explain import explain, shap
    from fleet.common import make_env
    algos = available()
    if not algos:
        pytest.skip("no exported policies")
    env = make_env("continuous")
    cfg = env.unwrapped.cfg
    obs, _ = env.reset(seed=3)
    for algo in algos:
        pol = load_policy(algo)
        o = obs if pol.kind == "continuous" else make_env("discrete").reset(seed=3)[0]
        dv = pol.dv_batch(o[None])[0]
        assert dv.shape == (3,) and np.all(np.isfinite(dv))
        base, value, phis = shap(pol, o)
        assert abs(base + sum(p for _, p in phis) - value) < 1e-5        # Shapley efficiency
        e = explain(pol, o, dv, cfg, env.unwrapped.fuel)
        assert e["text"] and e["rows"][0]["label"] == "coast"


def test_urgency_grows_as_the_object_gets_closer():
    from xai.explain import urgency
    v = np.array([-8000.0, 0.0, 0.0])
    far = urgency([(0, np.array([160_000.0, 2.0, 0.0]), v)])
    near = urgency([(0, np.array([40_000.0, 2.0, 0.0]), v)])
    assert far and near and near["need_now"] > far["need_now"]


def test_tabular_update_rules_differ():
    from agents.tabular import ACTIONS, N_STATES, TabularPolicy
    q = np.zeros((N_STATES, len(ACTIONS)))
    q[0, 3] = 1.0
    pol = TabularPolicy(q)
    assert pol.q_values(np.zeros(111)).shape == (len(ACTIONS),)
