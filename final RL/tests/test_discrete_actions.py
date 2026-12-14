"""Run from the project folder: python -m tests.test_discrete_actions"""
import numpy as np
 
from env.orbit_env import OrbitEnv
from wrappers.discrete_actions import DiscreteActions
 
 
def test_wrapper():
    env = DiscreteActions(OrbitEnv("configs/easy.yaml"))
    assert env.action_space.n == 20
    assert np.allclose(env.action(0), [0, 0, 0, -1])        # coast: no pulse
    assert env.action(19)[3] > 0                              # last action is the pulse
    assert np.allclose(env.action(1)[:3], [0.25, 0, 0])      # low burn on +x
    assert env.action(18)[3] < 0                              # burns never pulse
    obs, _ = env.reset(seed=0)
    for a in range(env.action_space.n):
        obs, r, term, trunc, info = env.step(a)
        assert np.isfinite(r)
        if term or trunc:
            env.reset()
    print("ok")
 
 
if __name__ == "__main__":
    test_wrapper()
 
