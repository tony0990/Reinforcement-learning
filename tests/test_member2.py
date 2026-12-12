"""Behavioural and integration checks for Member 2 (run with pytest)."""
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from env.interfaces import Detection, Threat, Track
from member2 import Member2Env
from safety import CollisionPredictor, SafetyShield, closest_approach, gaussian_disk_probability
from sensing import ActiveSensor, SensorConfig
from tracking import KalmanTracker, TrackerConfig


def threat(pos=(100, 0, 0), vel=(-10, 0, 0), radius=0.01, ident=1):
    return Threat(ident, "debris", np.array(pos, float), np.array(vel, float), radius)


def test_sensor_reference_and_inverse_fourth_signal():
    sensor = ActiveSensor()
    c = sensor.config
    p = sensor.detection_probability(c.reference_range_m, c.reference_radius_m)
    far = sensor.detection_probability(2 * c.reference_range_m, c.reference_radius_m)
    assert p == pytest.approx(c.reference_probability)
    assert -np.log1p(-p) / -np.log1p(-far) == pytest.approx(16)
    assert sensor.detection_probability(c.reference_range_m, 2 * c.reference_radius_m) > p
    assert sensor.detection_probability(c.range_m + 1, c.reference_radius_m) == 0


def test_sensor_cone_noise_and_energy_for_empty_pulse():
    config = SensorConfig(range_m=200, fov_deg=90, reference_probability=1,
                          position_noise_m=0, velocity_noise_mps=0)
    sensor = ActiveSensor(config)
    ts = [threat(), threat((-100, 0, 0), ident=2), threat((300, 0, 0), ident=3)]
    found = sensor.scan(np.zeros(6), ts, np.random.default_rng(1))
    assert [d.threat_id for d in found] == [1]
    np.testing.assert_array_equal(found[0].pos, ts[0].pos)
    sensor.scan(np.zeros(6), [], np.random.default_rng(2))
    assert sensor.energy_j == 2 * config.pulse_energy_j
    sensor.reset()
    assert sensor.pulses == 0 and sensor.energy_j == 0


def test_sensor_detection_rate_and_noise_are_calibrated():
    sensor = ActiveSensor(SensorConfig(reference_probability=0.5))
    obj = threat((sensor.config.reference_range_m, 0, 0))
    rng = np.random.default_rng(21)
    detections = []
    for _ in range(4000):
        detections.extend(sensor.scan(np.zeros(6), [obj], rng))
    assert len(detections) / 4000 == pytest.approx(0.5, abs=0.025)
    errors = np.array([d.pos - obj.pos for d in detections])
    assert abs(errors.mean()) < 0.25
    assert errors.std() == pytest.approx(sensor.config.position_noise_m, rel=0.05)


def test_tracker_predicts_without_pulses_then_expires():
    tracker = KalmanTracker(TrackerConfig(dt=2, max_coast_steps=2))
    first = tracker.update([Detection(1, np.zeros(3), np.array([3., 0, 0]))])[0]
    predicted = tracker.update([])[0]
    np.testing.assert_allclose(predicted.pos, [6, 0, 0])
    assert np.trace(predicted.cov) > np.trace(first.cov)
    assert len(tracker.update([])) == 1
    assert tracker.update([]) == []


def test_tracker_filters_noisy_motion_and_covariance_stays_psd():
    tracker = KalmanTracker()
    rng = np.random.default_rng(42)
    raw, filtered = [], []
    for k in range(150):
        true_pos, true_vel = np.array([200 + 3*k, -2*k, k], float), np.array([3., -2, 1])
        pos = true_pos + rng.normal(0, 5, 3)
        vel = true_vel + rng.normal(0, 0.1, 3)
        track = tracker.update([Detection(1, pos, vel)])[0]
        assert np.linalg.eigvalsh(track.cov).min() >= -1e-10
        raw.append(np.linalg.norm(pos - true_pos))
        filtered.append(np.linalg.norm(track.pos - true_pos))
    assert np.mean(np.square(filtered[20:])) < 0.5 * np.mean(np.square(raw[20:]))


def test_tracker_rejects_outlier_and_returns_independent_snapshots():
    tracker = KalmanTracker()
    track = tracker.update([Detection(1, np.zeros(3), np.ones(3))])[0]
    track.pos[:] = 1e9
    next_track = tracker.update([Detection(1, np.ones(3) * 1e6, np.ones(3))])[0]
    np.testing.assert_allclose(next_track.pos, np.ones(3))
    assert tracker.rejected_measurements == 1
    tracker.reset()
    assert tracker.update([]) == []


@pytest.mark.parametrize("pos_size,vel_size", [(2, 4), (4, 2)])
def test_tracker_rejects_mixed_position_velocity_dimensions(pos_size, vel_size):
    # Six total entries do not imply two valid 3-D coordinate vectors.
    tracker = KalmanTracker()
    with pytest.raises(ValueError, match="3-vectors"):
        tracker.update([Detection(1, np.zeros(pos_size), np.zeros(vel_size))])
    assert tracker.update([]) == []


def test_tca_and_miss_for_known_encounter():
    t, miss = closest_approach([100, 3, 0], [-10, 0, 0])
    assert t == 10 and miss == 3
    assert closest_approach([100, 3, 0], [10, 0, 0])[0] == -10
    assert closest_approach([3, 4, 0], [0, 0, 0]) == (0, 5)


@pytest.mark.parametrize("radius,sigma", [(5.5, 5), (1, 10), (5, 0.1), (1, 1), (0.1, 10)])
def test_pc_matches_exact_centered_isotropic_gaussian(radius, sigma):
    pc = gaussian_disk_probability([0, 0], np.eye(2) * sigma**2, radius)
    assert pc == pytest.approx(-math.expm1(-radius**2 / (2*sigma**2)), abs=2e-8)


def test_pc_is_rotation_invariant_and_falls_for_large_miss():
    cov = np.array([[25, 8], [8, 9]], float)
    mean = np.array([2, 3.])
    angle = 0.7
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    pc = gaussian_disk_probability(mean, cov, 5.5)
    rotated = gaussian_disk_probability(rot @ mean, rot @ cov @ rot.T, 5.5)
    assert rotated == pytest.approx(pc, abs=1e-9)
    assert gaussian_disk_probability([200, 200], cov, 5.5) < 1e-20


def test_predictor_uses_full_covariance_and_handles_past_and_horizon():
    predictor = CollisionPredictor(sigma_vel=0)
    cov = np.diag([25.] * 3 + [0.01] * 3)
    p, v = [100, 0, 0], [-10, 0, 0]
    assessed = predictor.assess(p, v, covariance=cov)
    expected = -math.expm1(-5.5**2 / (2 * 26))
    assert assessed.collision_probability == pytest.approx(expected, abs=2e-8)
    assert assessed.is_valid()
    assert predictor.assess(p, [10, 0, 0]).collision_probability == 0
    assert predictor.assess([10000, 0, 0], v).collision_probability == 0
    with pytest.raises(ValueError, match="nonzero"):
        predictor.assess(p, [0, 0, 0])


def encounter_state(miss=0, fuel=10):
    return dict(sat=np.zeros(6), fuel=fuel, t=0,
                tracks=[Track(1, np.array([100., miss, 0]), np.array([-10., 0, 0]),
                              np.diag([0.25] * 3 + [0.0001] * 3))])


def test_shield_keeps_safe_action_and_pulse():
    shield = SafetyShield()
    action = np.array([0., 0, 0, 1])
    np.testing.assert_array_equal(shield.filter(encounter_state(100), action), action)
    assert shield.interventions == 0


def test_shield_reduces_collision_risk_with_available_fuel():
    shield = SafetyShield()
    action = shield.filter(encounter_state(), [0, 0, 0, 1])
    assert np.linalg.norm(action[:3]) > 0 and action[3] == 1
    assert shield.last_risk_after < shield.last_risk_before
    assert shield.last_status == "overridden_safe" and shield.interventions == 1
    assert np.all(np.abs(action) <= 1)


def test_shield_reports_no_fuel_and_does_not_claim_safety():
    shield = SafetyShield()
    action = shield.filter(encounter_state(fuel=0), [0, 0, 0, -1])
    np.testing.assert_array_equal(action, [0, 0, 0, -1])
    assert shield.last_status == "no_fuel" and shield.last_risk_after > shield.threshold


def test_shield_checks_more_than_one_threat():
    state = encounter_state()
    state["tracks"].append(Track(2, np.array([0., 100, 0]), np.array([0., -10, 0]),
                                 state["tracks"][0].cov.copy()))
    shield = SafetyShield()
    action = shield.filter(state, [0, 0, 0, -1])
    assert shield._risk(state, action[:3]) <= shield.threshold


def test_member3_adapter_accepts_predictor():
    # Load Member 3's existing adapter without changing its source files.
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "orbit_rl_member3_repo_branch/baselines/collision_interface.py"
    spec = importlib.util.spec_from_file_location("member3_collision_adapter", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    predictor = CollisionPredictor()
    adapter = module.CallablePredictorAdapter(predictor.as_dict)
    assert adapter.assess([100, 3, 0], [-10, 0, 0], 5).is_valid()


def test_integration_energy_track_metadata_and_reset():
    config = dict(threats={"rate_per_step": 0.0})
    sensor = SensorConfig(reference_probability=1, position_noise_m=0, velocity_noise_mps=0)
    env = Member2Env(config, sensor_config=sensor, shield_enabled=False)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    obj = threat((1000, 50, 0), (-10, 0, 0))
    env.threats.append(obj)
    _, _, _, _, info = env.step([0, 0, 0, 1])
    assert len(env.tracks) == 1 and env.tracks[0].cov.shape == (6, 6)
    assert info["pulses"] == 1 and info["pulse_energy_j"] == sensor.pulse_energy_j
    assert info["track_estimates"][0]["id"] == obj.id
    env.threats = []
    _, _, _, _, info = env.step([0, 0, 0, -1])
    assert info["pulse_energy_j"] == 0 and info["sensor_energy_j"] == sensor.pulse_energy_j
    _, info = env.reset(seed=0)
    assert env.member2_tracker.update([]) == []
    assert info["sensor_energy_j"] == 0 and info["shield_interventions"] == 0
    env.close()


def test_integration_shield_avoids_a_known_collision():
    def run(enabled):
        env = Member2Env(dict(threats={"rate_per_step": 0.0}), shield_enabled=enabled,
                         sensor_config=SensorConfig(reference_probability=1,
                                                    position_noise_m=0.1, velocity_noise_mps=0.01))
        env.reset(seed=3)
        env.threats.append(threat((100, 0, 0), (-10, 0, 0), radius=0.3))
        collided = False
        for _ in range(12):
            _, _, term, trunc, info = env.step([0, 0, 0, 1])
            collided |= info["collision"]
            if term or trunc:
                break
        interventions = info["shield_interventions"]
        env.close()
        return collided, interventions
    assert run(False)[0]
    hit, count = run(True)
    assert not hit and count > 0


def test_integration_seed_reproducibility():
    def run():
        env = Member2Env("configs/easy.yaml", shield_enabled=False)
        snapshots = []
        env.reset(seed=12)
        for _ in range(45):
            obs, reward, term, trunc, info = env.step([0, 0, 0, 1])
            snapshots.append(obs)
            if term or trunc:
                break
        env.close()
        return np.array(snapshots)
    np.testing.assert_array_equal(run(), run())


@pytest.mark.parametrize("factory", [lambda: SensorConfig(range_m=-1),
                                     lambda: TrackerConfig(dt=0),
                                     lambda: CollisionPredictor(hard_body_radius=-1),
                                     lambda: SafetyShield(threshold=0)])
def test_invalid_settings_are_rejected(factory):
    with pytest.raises(ValueError):
        factory()
