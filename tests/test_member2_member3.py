"""End-to-end checks for real covariance, reward accounting and policy inputs."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "orbit_rl_member3_repo_branch"))
from baselines.rule_based import Track as PolicyTrack, ManeuverSelector, assess_track
from eval.runner import run_episode
from eval.metrics import UnnecessaryCriterion
from experiments.orbit_env_setup import base_reward_config, make_env_factory, parse_obs, rule_based_factory
from env.interfaces import Threat
from env.orbit_env import load_config
from member2 import Member2Env
from sensing import SensorConfig
from safety import CollisionPredictor, SafetyShield


def test_parser_delivers_full_covariance_and_predictor_uses_it():
    cfg = load_config({"threats": {"rate_per_step": 0}})
    env = Member2Env(cfg, shield_enabled=False, sensor_config=SensorConfig(reference_probability=1))
    try:
        env.reset(seed=2)
        env.threats.append(Threat(1, "debris", np.array([100., 3, 0]), np.array([-10., 0, 0]), .3))
        obs, _, _, _, info = env.step([0, 0, 0, 1])
        picture = parse_obs(obs, cfg, info)
        np.testing.assert_array_equal(picture.tracks[0].cov, env.tracks[0].cov)
        predictor = CollisionPredictor()
        a = assess_track(predictor, picture.tracks[0])
        b = predictor.assess(picture.tracks[0].rel_pos, picture.tracks[0].rel_vel,
                             covariance=env.tracks[0].cov)
        assert a.collision_probability == b.collision_probability
    finally:
        env.close()


def test_burn_selector_forwards_covariance_for_every_candidate():
    class Spy:
        count = 0
        def assess(self, p, v, s, *, covariance=None):
            assert covariance is not None and covariance[0, 3] == 0.2
            self.count += 1
            return CollisionPredictor().assess(p, v, s, covariance=covariance)
    covariance = np.eye(6)
    covariance[0, 3] = covariance[3, 0] = .2
    track = PolicyTrack(np.array([100., 0, 0]), np.array([-10., 0, 0]), 1, covariance)
    spy = Spy()
    ManeuverSelector(spy, dv_levels=(1.,)).select([track], 1e-4)
    assert spy.count > 1


def test_default_factory_really_uses_member2_and_member3_reward():
    env = make_env_factory({"max_steps": 4, "threats": {"rate_per_step": 0}})()
    try:
        assert isinstance(env.env, Member2Env)
        assert env.env.member2_shield is None
        obs, info = env.reset(seed=4)
        for pulse in (1, 1, -1):
            obs, _, _, _, info = env.step([0, 0, 0, pulse])
            assert env.env.reward_fn.last_components["sensing"] == pytest.approx(-.005 if pulse > 0 else 0)
    finally:
        env.close()


def test_policy_receives_estimates_without_evaluation_truth():
    env = make_env_factory({"max_steps": 4, "threats": {"rate_per_step": 0}})()
    class SpyAgent:
        name = "spy"
        def reset(self, seed): pass
        def act(self, obs, info):
            assert "track_estimates" in info
            assert not any(key.startswith("truth") for key in info)
            assert "miss_events" not in info and "threats_spawned_total" not in info
            assert "min_miss" not in info
            return [0, 0, 0, 1]
    try:
        record = run_episode(env, SpyAgent(), 1, UnnecessaryCriterion())
        assert record.pulses == 4 and record.sensor_energy_j == 40
    finally:
        env.close()


def test_rule_based_factory_selects_real_predictor_and_info_parser():
    agent = rule_based_factory("industry", load_config())
    assert isinstance(agent.predictor, CollisionPredictor)
    assert agent.parse_with_info is not None


def test_short_notice_collision_gets_best_effort_burn_instead_of_coasting():
    from env.interfaces import Track
    state = dict(sat=np.zeros(6), fuel=10, tracks=[Track(1, np.array([10., 0, 0]),
                          np.array([-10., 0, 0]), np.eye(6) * .01)])
    shield = SafetyShield()
    output = shield.filter(state, [0, 0, 0, -1])
    assert np.linalg.norm(output[:3]) > 0
    assert shield.last_status == "best_effort"
    assert np.max(np.abs(output)) <= 1


def test_probe_counts_one_miss_per_threat_and_records_untracked_collision():
    from eval.orbit_env_probe import OrbitEnvProbe
    env = OrbitEnvProbe(Member2Env({"max_steps": 10, "threats": {"rate_per_step": 0}}, shield_enabled=False))
    try:
        env.reset(seed=1)
        env.env.threats.append(Threat(1, "debris", np.array([1000., 100, 0]), np.array([-1000., 0, 0]), .3))
        events = []
        for _ in range(5):
            _, _, _, _, info = env.step([0, 0, 0, -1])
            events.extend(info["miss_events"])
        assert events == pytest.approx([100.])
        env.reset(seed=2)
        env.env.threats.append(Threat(2, "debris", np.array([10., 0, 0]), np.array([-10., 0, 0]), .3))
        _, _, term, _, info = env.step([0, 0, 0, -1])
        assert term and not info["collision_diagnostics"][0]["tracked_before_action"]
        assert "collision_diagnostics" not in env.agent_info(info)
    finally:
        env.close()
