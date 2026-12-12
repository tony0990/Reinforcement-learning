"""Integration tests against Member 1's real OrbitEnv (run from the repo root)."""
import math
import numpy as np
import pytest

from env.orbit_env import OrbitEnv, load_config
from env.interfaces import Threat
from eval import evaluate_agent, NeverManoeuvreAgent
from eval.orbit_env_probe import OrbitEnvProbe
from experiments.orbit_env_setup import (base_reward_config, criterion, make_env_factory, parse_obs, rule_based_factory)
from rewards import OrbitReward, RewardConfig

CFG = load_config()


def test_preset_matches_env_config():
    rc = RewardConfig.for_orbit_env(CFG)
    assert rc.horizon_t == CFG["max_steps"] * CFG["dt"] and rc.d_hard == CFG["sat_radius_m"] and rc.pos_key == "sat"


def test_reward_plugs_into_env_and_stays_finite():
    env = OrbitEnv(reward_fn=OrbitReward(base_reward_config()))
    env.reset(seed=0)
    for _ in range(80):
        _, r, term, trunc, info = env.step(env.action_space.sample())
        assert math.isfinite(r)
        if term or trunc:
            break
    assert set(info) == {"dv", "fuel_left", "min_miss", "collision", "pulses"}      # env contract untouched


def test_collision_gives_collision_penalty_and_no_survival_bonus():
    rf = OrbitReward(base_reward_config())
    env = OrbitEnv({"threats": {"rate_per_step": 0.0}}, reward_fn=rf)
    env.reset(seed=0)
    env.threats.append(Threat(1, "debris", np.array([0, 9000.0, 0]), np.array([0, -9000.0, 0]), 0.3))
    _, r, term, _, info = env.step(np.zeros(4))
    assert term and info["collision"] and r <= -rf.cfg.w_collision and rf.last_components["survival"] == 0.0


def test_horizon_bonus_paid_once_on_last_step_only():
    rf = OrbitReward(base_reward_config())
    env = OrbitEnv({"max_steps": 5, "threats": {"rate_per_step": 0.0}}, reward_fn=rf)
    env.reset(seed=0)
    surv = []
    for k in range(5):
        env.step(np.array([0, 0, 0, -1.0])); surv.append(rf.last_components["survival"])
    # horizon_t in the preset is from the DEFAULT config (600 s): rebuild for this 5-step env
    rf2 = OrbitReward(RewardConfig.for_orbit_env(load_config({"max_steps": 5})))
    env = OrbitEnv({"max_steps": 5, "threats": {"rate_per_step": 0.0}}, reward_fn=rf2)
    env.reset(seed=0)
    s2 = []
    for k in range(5):
        env.step(np.array([0, 0, 0, -1.0])); s2.append(rf2.last_components["survival"])
    assert s2[:-1] == [rf2.cfg.w_survival] * 4 and s2[-1] == rf2.cfg.w_survival + rf2.cfg.w_terminal_survival


def test_pulse_cost_follows_action_not_cumulative_info():
    rf = OrbitReward(base_reward_config())
    env = OrbitEnv({"threats": {"rate_per_step": 0.0}}, reward_fn=rf)
    env.reset(seed=0)
    costs = []
    for a3 in (1.0, 1.0, -1.0):
        env.step(np.array([0, 0, 0, a3])); costs.append(rf.last_components["sensing"])
    assert costs[0] == costs[1] < 0 and costs[2] == 0.0          # second pulse is not charged twice (info['pulses'] is cumulative)


def test_probe_counters_are_per_episode_and_per_step():
    p = OrbitEnvProbe(OrbitEnv(reward_fn=OrbitReward(base_reward_config())))
    for seed in (0, 1):
        _, info = p.reset(seed=seed)
        assert info["threats_spawned_total"] == 0
        pulses = 0
        for k in range(30):
            _, _, te, tr, info = p.step(np.array([0, 0, 0, 1.0 if k % 2 == 0 else -1.0]))
            pulses += info["pulses"]
            if te or tr:
                break
        assert pulses == (k // 2 + 1 if not (te or tr) else pulses) and info["threats_spawned_total"] > 0
        assert "reward_components" in info


def test_probe_reports_realised_miss_and_ground_truth_risk():
    p = OrbitEnvProbe(OrbitEnv({"threats": {"rate_per_step": 0.0}}, reward_fn=OrbitReward(base_reward_config())))
    p.reset(seed=0)
    p.env.threats.append(Threat(1, "debris", np.array([0, 9000.0, 0]), np.array([0, -9000.0, 0]), 0.3))
    p.env.generator._next_id = 1
    _, _, term, _, info = p.step(np.zeros(4))
    assert info["truth_min_miss_coast"] < 1.0 and term and len(info["miss_events"]) == 1 and info["miss_events"][0] < 1.0


def test_same_seed_same_scenario_for_different_agents():
    ef = make_env_factory()
    a, b = ef(), ef()
    a.reset(seed=7); b.reset(seed=7)
    ta = [a.step(np.array([0, 0, 0, -1.0]))[4]["threats_spawned_total"] for _ in range(20)]
    tb = [b.step(np.array([1.0, 0, 0, 1.0]))[4]["threats_spawned_total"] for _ in range(20)]
    assert ta == tb                                    # spawn schedule independent of the agent's actions


def test_rule_based_dodges_on_real_env_better_than_idle():
    ef = make_env_factory()
    seeds = list(range(300000, 300010))
    rb = evaluate_agent(ef, lambda: rule_based_factory("industry", CFG), "rb", seeds, criterion())
    nv = evaluate_agent(ef, lambda: NeverManoeuvreAgent(ef().action_space), "nv", seeds, criterion())
    assert rb.metrics["survival_rate"]["value"] > nv.metrics["survival_rate"]["value"]
    assert rb.metrics["collisions_per_1000_threats"]["value"] < nv.metrics["collisions_per_1000_threats"]["value"]


def test_observation_parser_roundtrip():
    env = OrbitEnv({"threats": {"rate_per_step": 0.0}})
    env.reset(seed=0)
    th = Threat(1, "debris", np.array([0, 90000.0, 0]), np.array([0, -9000.0, 0]), 0.3)
    env.threats.append(th)
    obs, *_ = env.step(np.array([0, 0, 0, 1.0]))
    pic = parse_obs(obs, CFG)
    assert len(pic.tracks) == 1 and np.allclose(pic.tracks[0].rel_vel, th.vel - env.sat[3:], atol=1.0)
