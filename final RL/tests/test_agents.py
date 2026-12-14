"""Smoke tests for Member 5's agents (a few seconds each).

Run from the repo root:  python -m tests.test_agents
"""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np

from agents import dqn, sac
from agents.common import make_orbit_env

CONFIG = "configs/easy.yaml"
STEPS = 5_200   # a little above learning_starts (5000) so a few gradient updates really run


def _remove(path):
    if os.path.exists(path):
        os.remove(path)


def test_make_orbit_env():
    env = make_orbit_env(CONFIG)
    obs, _ = env.reset(seed=0)
    assert env.action_space.shape == (4,)
    assert obs.shape == env.observation_space.shape
    obs, r, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
    for key in ("dv", "fuel_left", "min_miss", "collision", "pulses"):
        assert key in info, key


def test_features_and_gate_switches():
    plain = make_orbit_env(CONFIG, features=False)
    full = make_orbit_env(CONFIG, features=True)
    gated = make_orbit_env(CONFIG, gate=True)
    assert plain.observation_space.shape[0] < full.observation_space.shape[0]
    assert gated.observation_space.shape == full.observation_space.shape
    gated.reset(seed=0)
    _, _, _, _, info = gated.step(np.array([1, 1, 1, -1], dtype=np.float32))
    assert info["dv"] == 0.0      # no pulse yet, so no tracked threat, so no thrust


def test_dqn_env_is_discrete():
    env = dqn.make_env(CONFIG)
    assert env.action_space.n == 20
    env.reset(seed=0)
    env.step(0)    # coast
    env.step(19)   # pulse only


def test_dqn_trains_and_acts():
    tag = "test_tmp_dqn"
    model = dqn.train(CONFIG, steps=STEPS, tag=tag)
    try:
        env = dqn.make_env(CONFIG, gate=True)
        obs, _ = env.reset(seed=1)
        action, _ = model.predict(obs, deterministic=True)
        assert 0 <= int(action) < 20
        assert os.path.exists(f"models/{tag}.zip")
    finally:
        _remove(f"models/{tag}.zip")


def test_sac_trains_and_acts():
    tag = "test_tmp_sac"
    model = sac.train(CONFIG, steps=STEPS, tag=tag)
    try:
        env = sac.make_env(CONFIG, gate=True)
        obs, _ = env.reset(seed=1)
        action, _ = model.predict(obs, deterministic=True)
        assert action.shape == env.action_space.shape
        assert os.path.exists(f"models/{tag}.zip")
    finally:
        _remove(f"models/{tag}.zip")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok:", name)
    print("all ok")
