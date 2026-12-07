import math
import numpy as np
from experiments.common import make_env_factory, rule_based_factory
from eval import evaluate_agent, NeverManoeuvreAgent
from orbit_mock import OrbitMockEnv
from rewards import make_reward

def test_env_info_contract_keys():
    env = OrbitMockEnv(reward_fn=make_reward()); env.reset(seed=0)
    _, r, te, tr, info = env.step(np.zeros(4))
    for k in ("dv", "fuel_left", "min_miss", "collision", "pulses"):
        assert k in info
    assert math.isfinite(r) and "reward_components" in info

def test_reward_wired_into_env_is_finite_over_episode():
    env = OrbitMockEnv(reward_fn=make_reward()); env.reset(seed=3); done = False
    while not done:
        _, r, te, tr, _ = env.step(env.action_space.sample()); done = te or tr
        assert math.isfinite(r)

def test_rule_based_beats_never_manoeuvre_on_collisions():
    ef = make_env_factory(); seeds = list(range(200000, 200040))
    rb = evaluate_agent(ef, lambda: rule_based_factory("conservative"), "rb", seeds)
    nv = evaluate_agent(ef, lambda: NeverManoeuvreAgent(ef().action_space), "nv", seeds)
    assert rb.metrics["collisions_per_1000_threats"]["collisions"] < nv.metrics["collisions_per_1000_threats"]["collisions"]
