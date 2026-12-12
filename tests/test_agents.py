"""Smoke tests for Member 5's agents (fast, a few seconds each).

Run from the repo root:  python -m tests.test_agents
"""
import os
import tempfile

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np

from agents import dqn, sac
from agents.common import make_orbit_env

CONFIG = "configs/easy.yaml"
STEPS = 1_200   # just above learning_starts (1000) so a few gradient updates really run


def test_make_orbit_env():
    env = make_orbit_env(CONFIG)
    obs, _ = env.reset(seed=0)
    assert env.action_space.shape == (4,)
    assert obs.shape == env.observation_space.shape
    obs, r, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
    for key in ("dv", "fuel_left", "min_miss", "collision", "pulses"):
        assert key in info, key


def test_dqn_env_is_discrete():
    env = dqn.make_env(CONFIG)
    assert env.action_space.n == 20
    env.reset(seed=0)
    env.step(0)    # coast
    env.step(19)   # pulse only


def test_dqn_trains_and_acts():
    with tempfile.TemporaryDirectory() as d:
        model = dqn.train(CONFIG, steps=STEPS, save=os.path.join(d, "dqn"))
        env = dqn.make_env(CONFIG)
        obs, _ = env.reset(seed=1)
        action, _ = model.predict(obs, deterministic=True)
        assert 0 <= int(action) < 20
        assert os.path.exists(os.path.join(d, "dqn.zip"))


def test_sac_trains_and_acts():
    with tempfile.TemporaryDirectory() as d:
        model = sac.train(CONFIG, steps=STEPS, save=os.path.join(d, "sac"))
        env = sac.make_env(CONFIG)
        obs, _ = env.reset(seed=1)
        action, _ = model.predict(obs, deterministic=True)
        assert action.shape == (4,)
        assert os.path.exists(os.path.join(d, "sac.zip"))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok:", name)
    print("all ok")
