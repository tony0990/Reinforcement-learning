"""Member 1/2 acceptance checks against the existing public interfaces."""
import numpy as np
import pytest

from env.interfaces import Detection, Threat
from env.orbit_env import OrbitEnv
from member2 import Member2Env
from safety import SafetyShield
from sensing import ActiveSensor, SensorConfig
from tracking import KalmanTracker
from render.renderer import H as RH, W as RW   # frame size follows the renderer


def static_config(**overrides):
    return dict(threats={"rate_per_step": 0.0}, **overrides)


def test_modules_plug_into_unmodified_orbit_env():
    sensor, tracker, shield = ActiveSensor(), KalmanTracker(), SafetyShield()
    env = OrbitEnv(static_config(), sensor=sensor, tracker=tracker, shield=shield)
    try:
        obs, info = env.reset(seed=7)
        assert env.observation_space.contains(obs)
        obs, reward, terminated, truncated, info = env.step([0, 0, 0, 1])
        assert env.observation_space.contains(obs) and np.isfinite(reward)
        assert set(info) == {"dv", "fuel_left", "min_miss", "collision", "pulses"}
        assert sensor.pulses == 1
    finally:
        env.close()


def test_sensor_stream_does_not_change_generated_threats():
    def run(pulse):
        env = Member2Env(dict(max_steps=40, threats={"rate_per_step": 0.3,
                         "attack_fraction": 0.0, "miss_sigma_m": 5000,
                         "shower_prob": 0.0}), shield_enabled=False)
        samples = []
        try:
            env.reset(seed=100)
            for _ in range(40):
                _, _, terminated, truncated, _ = env.step([0, 0, 0, pulse])
                samples.append([(th.id, th.kind, th.pos.copy(), th.vel.copy(), th.radius)
                                for th in env.threats])
                if terminated or truncated:
                    break
        finally:
            env.close()
        return samples
    on, off = run(1), run(-1)
    assert any(step for step in on), "The test must actually contain threats"
    assert len(on) == len(off)
    for a, b in zip(on, off):
        assert len(a) == len(b)
        for ta, tb in zip(a, b):
            assert ta[:2] == tb[:2] and ta[4] == tb[4]
            np.testing.assert_array_equal(ta[2], tb[2])
            np.testing.assert_array_equal(ta[3], tb[3])


def test_sensor_stream_is_repeatable_but_does_not_reseed_on_reset_none():
    env = Member2Env(static_config(), shield_enabled=False,
                     sensor_config=SensorConfig(reference_probability=1))
    obj = Threat(1, "debris", np.array([1000., 500, 0]), np.array([-10., 0, 0]), 0.1)
    try:
        def sample(seed):
            env.reset(seed=seed)
            env.threats.append(Threat(obj.id, obj.kind, obj.pos.copy(), obj.vel.copy(), obj.radius))
            env.step([0, 0, 0, 1])
            return env.tracks[0].pos.copy()
        first = sample(17)
        np.testing.assert_array_equal(sample(17), first)
        assert not np.array_equal(sample(None), first)
    finally:
        env.close()


def test_all_module_state_clears_at_episode_boundary():
    env = Member2Env(static_config())
    try:
        env.reset(seed=8)
        env.member2_tracker.update([Detection(99, np.zeros(3), np.ones(3))])
        env.member2_tracker.rejected_measurements = 3
        env.member2_sensor.energy_j = 80
        env.member2_sensor.pulses = 8
        env.member2_shield.interventions = 4
        env.member2_shield.last_status = "best_effort"
        obs, info = env.reset(seed=8)
        assert env.member2_tracker.update([]) == []
        assert env.member2_tracker.rejected_measurements == 0
        assert env.member2_sensor.pulses == 0 and env.member2_sensor.energy_j == 0
        assert env.member2_shield.interventions == 0 and env.member2_shield.last_status == "idle"
        assert info["track_estimates"] == []
        assert np.count_nonzero(obs[7:]) == 0
    finally:
        env.close()


def test_metadata_and_observation_slots_use_same_units_and_order():
    env = Member2Env(static_config(threat_slots=2), shield_enabled=False,
                     sensor_config=SensorConfig(reference_probability=1,
                                                position_noise_m=0, velocity_noise_mps=0))
    try:
        env.reset(seed=5)
        for ident, distance in ((1, 5000), (2, 1000), (3, 3000)):
            env.threats.append(Threat(ident, "debris", np.array([distance, 50., 0]),
                                      np.array([-10., 0, 0]), 0.1))
        obs, _, _, _, info = env.step([0, 0, 0, 1])
        assert [tr["id"] for tr in info["track_estimates"]] == [2, 3]
        for i, tr in enumerate(info["track_estimates"]):
            slot = obs[7 + 7*i:14 + 7*i]
            np.testing.assert_allclose(slot[:3] * env.cfg["sensor_range_m"], tr["pos"] - env.sat[:3], atol=1e-3)
            np.testing.assert_allclose(slot[3:6] * 1000, tr["vel"] - env.sat[3:], atol=1e-6)
            assert slot[6] == 1 and tr["cov"].shape == (6, 6)
        info["track_estimates"][0]["cov"][:] = 1e10
        assert not np.all(env.tracks[1].cov == 1e10)
    finally:
        env.close()


def test_shield_uses_previous_tracks_and_does_not_see_current_pulse():
    env = Member2Env(static_config(), sensor_config=SensorConfig(reference_probability=1,
                                                                               position_noise_m=0.1))
    try:
        env.reset(seed=3)
        env.threats.append(Threat(1, "debris", np.array([100., 0, 0]), np.array([-10., 0, 0]), 0.3))
        _, _, _, _, first = env.step([0, 0, 0, 1])
        assert first["shield_interventions"] == 0 and len(env.tracks) == 1
        _, _, _, _, second = env.step([0, 0, 0, -1])
        assert second["shield_interventions"] >= 1
        assert env.last_action[3] < 0
        assert second["pulses"] == 1 and second["pulse_energy_j"] == 0
    finally:
        env.close()


@pytest.mark.parametrize("fuel", [0.0, 10.0])
def test_thrust_and_fuel_follow_member1_physics(fuel):
    config = static_config(fuel_kg=max(fuel, 0.01))
    base, integrated = OrbitEnv(config), Member2Env(config)
    try:
        base.reset(seed=4)
        integrated.reset(seed=4)
        base.fuel = integrated.fuel = fuel
        action = [0.25, -0.5, 0.1, -1]
        _, _, _, _, a = base.step(action)
        _, _, _, _, b = integrated.step(action)
        np.testing.assert_array_equal(base.sat, integrated.sat)
        assert a["dv"] == b["dv"] and a["fuel_left"] == b["fuel_left"]
    finally:
        base.close()
        integrated.close()


def test_member1_rgb_renderer_accepts_member2_tracks():
    env = Member2Env(static_config(), render_mode="rgb_array",
                     sensor_config=SensorConfig(reference_probability=1))
    try:
        env.reset(seed=10)
        env.threats.append(Threat(1, "debris", np.array([1000., 100, 0]), np.array([-10., 0, 0]), 0.1))
        env.step([0, 0, 0, 1])
        assert len(env.tracks) == 1
        frame = env.render()
        assert frame.shape == (RH, RW, 3) and frame.dtype == np.uint8
    finally:
        env.close()
