import math
import numpy as np
import pytest
from rewards import OrbitReward, RewardConfig, reward, ABLATION_VARIANTS
from rewards.config import variant_config
from rewards.components import (close_approach_penalty, collision_penalty, fuel_penalty, sensing_cost,
                                station_keeping_reward, survival_reward, finite)

C = RewardConfig()
S = {"pos": [0.0, 0.0, 0.0]}
def info(**kw):
    d = dict(dv=0.0, pulses=0, min_miss=float("inf"), collision=False, terminated=False, truncated=False)
    d.update(kw); return d

def test_survival_positive_per_step():
    assert OrbitReward()(None, None, S, info()) > 0
    assert survival_reward(C, False, False) == C.w_survival

def test_terminal_bonus_once_only_at_horizon():
    assert survival_reward(C, False, True) == C.w_survival + C.w_terminal_survival
    assert survival_reward(C, False, False) == C.w_survival       # intermediate steps get no bonus

def test_collision_penalty_dominates():
    r = OrbitReward()
    v = r(None, None, S, info(collision=True, terminated=True))
    assert v <= -C.w_collision + 1 and r.last_components["survival"] == 0.0
    assert collision_penalty(C, False) == 0.0

def test_early_termination_no_bonus_and_penalised():
    r = OrbitReward()
    r(None, None, S, info(terminated=True))
    assert r.last_components["survival"] == -C.w_early_termination

def test_fuel_penalty_monotone_and_nonpositive():
    assert fuel_penalty(C, 0.0) == 0.0
    assert fuel_penalty(C, 0.1) < 0 and fuel_penalty(C, 0.5) < fuel_penalty(C, 0.1)

def test_close_approach_bounded_monotone():
    far = close_approach_penalty(C, C.d_safe * 2)
    mid = close_approach_penalty(C, (C.d_safe + C.d_hard) / 2)
    hard = close_approach_penalty(C, 0.0)
    assert far == 0.0 and hard == -C.w_close and hard < mid < far
    assert close_approach_penalty(C, -5.0) == -C.w_close         # no singularity / negative distance
    assert close_approach_penalty(C, float("inf")) == 0.0 and close_approach_penalty(C, None) == 0.0

def test_station_keeping_decreases_with_deviation_and_gate():
    assert station_keeping_reward(C, 0.0) == C.w_station
    assert station_keeping_reward(C, 300.0) < station_keeping_reward(C, 10.0)
    assert station_keeping_reward(C, 0.0, min_miss=C.d_safe / 2) == 0.0       # gated near threats
    assert station_keeping_reward(C, 0.0, min_miss=C.d_safe * 2) == C.w_station
    assert station_keeping_reward(C, None) == 0.0

def test_sensing_cost_linear():
    assert sensing_cost(C, 0) == 0.0
    assert sensing_cost(C, 2) == pytest.approx(2 * sensing_cost(C, 1))
    assert sensing_cost(C, 1, pulse_energy=2.0) == pytest.approx(2 * sensing_cost(C, 1))

def test_sensing_cheaper_than_one_close_approach_step():
    assert abs(sensing_cost(C, 1)) < abs(close_approach_penalty(C, C.d_hard))

def test_aggregation_equals_sum_of_components():
    r = OrbitReward()
    v = r(None, None, {"pos": [50, 0, 0]}, info(dv=0.2, pulses=1, min_miss=100.0))
    assert v == pytest.approx(sum(r.last_components.values()))
    assert set(r.last_components) == {"survival", "fuel", "collision", "close_approach", "station_keeping", "sensing"}

@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), None, "x"])
def test_invalid_numbers_never_produce_nan(bad):
    r = OrbitReward()
    v = r(None, None, {"pos": [bad, 0, 0] if isinstance(bad, float) else bad},
          info(dv=bad, pulses=bad, min_miss=bad))
    assert math.isfinite(v)

def test_missing_info_fields_safe():
    with pytest.warns(RuntimeWarning):
        v = OrbitReward()(None, None, {}, {})
    assert math.isfinite(v)

def test_module_level_contract_function():
    assert isinstance(reward(None, None, S, info()), float)

def test_attribute_state_supported():
    class St: pos = np.array([1.0, 2.0, 3.0])
    assert math.isfinite(OrbitReward()(None, None, St(), info()))

@pytest.mark.parametrize("variant,zeroed", [("no_fuel", "w_fuel"), ("no_close_approach", "w_close"),
                                           ("no_station_keeping", "w_station"), ("no_sensing", "w_pulse")])
def test_ablation_variants_zero_the_term(variant, zeroed):
    assert getattr(variant_config(C, variant), zeroed) == 0.0
    assert variant_config(C, "full") == C
    assert variant in ABLATION_VARIANTS

def test_config_roundtrip_and_unknown_key():
    assert RewardConfig.from_dict(C.to_dict()) == C
    with pytest.raises(KeyError):
        RewardConfig.from_dict({"nope": 1})

def test_yaml_default_matches_dataclass():
    from rewards import load_reward_config
    assert load_reward_config("configs/reward_default.yaml") == C

def test_clip():
    r = OrbitReward(RewardConfig(w_collision=1e9, reward_clip=10.0))
    assert r(None, None, S, info(collision=True, terminated=True)) == -10.0
