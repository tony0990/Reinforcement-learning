import numpy as np
import pytest
from baselines import (RuleBasedAgent, ThresholdPolicy, ManeuverSelector, FallbackPredictor, ThreatAssessment,
                       CallablePredictorAdapter, make_rule_based, INDUSTRY_THRESHOLD, CONSERVATIVE_THRESHOLD)
from baselines.rule_based import ThreatPicture, Track

def A(pc, tca=100.0): return ThreatAssessment(tca, 10.0, pc)

def test_threshold_values():
    assert INDUSTRY_THRESHOLD == 1e-4 and CONSERVATIVE_THRESHOLD == 1e-5

def test_below_both_no_maneuver():
    for thr in (1e-4, 1e-5):
        assert not ThresholdPolicy(thr).should_maneuver([A(1e-6)])

def test_between_thresholds_only_conservative_triggers():
    pc = 5e-5
    assert not ThresholdPolicy(1e-4).should_maneuver([A(pc)])
    assert ThresholdPolicy(1e-5).should_maneuver([A(pc)])

def test_above_both_triggers():
    for thr in (1e-4, 1e-5):
        assert ThresholdPolicy(thr).should_maneuver([A(1e-2)])

def test_invalid_or_missing_predictions_do_not_trigger_or_crash():
    p = ThresholdPolicy(1e-5)
    assert not p.should_maneuver([None, A(float("nan")), A(2.0), A(1e-2, tca=-5.0)])

def test_bad_threshold():
    with pytest.raises(ValueError): ThresholdPolicy(0.0)

def head_on(miss=0.0, sigma=15.0):
    # threat 1000 km away closing at 10 km/s along -x with lateral offset `miss`
    return Track(np.array([1e6, miss, 0.0]), np.array([-1e4, 0.0, 0.0]), sigma)

def agent(kind="industry", **kw):
    return make_rule_based(kind, parse=lambda o: o, pulse_period=1, station_keeping=False, **kw)

def test_no_threat_coasts_and_pulses():
    a = agent(); act = a.act(ThreatPicture([]))
    assert np.allclose(act[:3], 0) and act[3] > 0

def test_collision_course_triggers_burn_that_lowers_pc():
    a = agent(); pic = ThreatPicture([head_on(0.0)])
    act = a.act(pic); dv = act[:3] * a.dv_max
    assert np.linalg.norm(dv) > 0
    pred = FallbackPredictor()
    t = pic.tracks[0]
    before = pred.assess(t.rel_pos, t.rel_vel, t.sigma_pos).collision_probability
    after = pred.assess(t.rel_pos, t.rel_vel - dv, t.sigma_pos).collision_probability
    assert after < before and a.selector.last_status in ("safe", "best_effort")

def test_deterministic():
    pic = ThreatPicture([head_on(5.0)])
    assert np.array_equal(agent().act(pic), agent().act(pic))

def test_far_miss_no_unnecessary_burn():
    a = agent(); act = a.act(ThreatPicture([head_on(1000.0)]))
    assert np.allclose(act[:3], 0)

def test_multiple_threats_burn_safe_for_all():
    pred = FallbackPredictor(sigma_vel=0.01)
    t1 = Track(np.array([2e6, 0.0, 0.0]), np.array([-1e4, 0.0, 0.0]), 15.0)
    t2 = Track(np.array([0.0, 1.6e6, 0.0]), np.array([0.0, -1e4, 0.0]), 15.0)   # second threat from +y
    a = make_rule_based("industry", parse=lambda o: o, station_keeping=False, predictor=pred)
    pic = ThreatPicture([t1, t2])
    dv = a.act(pic)[:3] * a.dv_max
    assert np.linalg.norm(dv) > 0
    worst = max(pred.assess(t.rel_pos, t.rel_vel - dv, t.sigma_pos).collision_probability for t in pic.tracks)
    assert worst < 1e-4 and a.selector.last_status == "safe"
    assert abs(dv[2]) > 0 or np.linalg.norm(dv[:2]) > 0      # a burn good for one threat alone (e.g. along +/-x) is rejected if unsafe for the other

def test_no_safe_maneuver_available_reports_status():
    sel = ManeuverSelector(FallbackPredictor(), dv_levels=(1e-9,))    # burns too small to help
    out = sel.select([head_on(0.0)], 1e-5)
    assert sel.last_status in ("no_improvement", "best_effort")

class Boom:
    def assess(self, *a): raise RuntimeError("bad data")

def test_predictor_exception_is_handled():
    a = RuleBasedAgent(1e-4, predictor=Boom(), parse=lambda o: o, station_keeping=False)
    act = a.act(ThreatPicture([head_on(0.0)]))
    assert np.allclose(act[:3], 0)

def test_adapter_formats():
    f = lambda p, v, s: (10.0, 5.0, 1e-3)
    assert CallablePredictorAdapter(f).assess(None, None, 1).collision_probability == 1e-3
    g = lambda p, v, s: {"tca": 1, "miss_distance": 2, "collision_probability": 0.5}
    assert CallablePredictorAdapter(g).assess(None, None, 1).miss_distance == 2

def test_station_keeping_recovery_when_off_slot():
    a = make_rule_based("industry", parse=lambda o: o, station_keeping=True)
    pic = ThreatPicture([], sat_pos=np.array([500.0, 0, 0]), sat_vel=np.zeros(3))
    act = a.act(pic)
    assert act[0] < 0                                   # burns back towards the slot
