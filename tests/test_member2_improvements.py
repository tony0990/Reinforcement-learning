import numpy as np
import pytest

from member2 import Member2Env
from env.orbit_env import load_config
from sensing import ActiveSensor, SensorConfig, powered_sensor
from safety.preventive import PreventiveController
from safety.slot_control import SlotController
from sensing.adaptive import AdaptiveEnergyPolicy
from env.interfaces import Track


def test_power_profile_scales_signal_and_charges_actual_energy():
    base=ActiveSensor(powered_sensor(10))
    stronger=ActiveSensor(powered_sensor(40))
    p=base.detection_probability(300000,.005)
    q=stronger.detection_probability(300000,.005)
    assert -np.log1p(-q)/-np.log1p(-p) == pytest.approx(4)
    stronger.scan(np.zeros(6),[],np.random.default_rng(1))
    assert stronger.energy_j == 40
    assert powered_sensor(10) == SensorConfig()


def test_preventive_policy_holds_bounded_reference_without_threats():
    cfg=load_config({'max_steps':150,'threats':{'rate_per_step':0}})
    env=Member2Env(cfg,shield_enabled=False)
    agent=PreventiveController(cfg)
    try:
        obs,_=env.reset(seed=0)
        offsets=[]
        for _ in range(150):
            a=agent.act(obs)
            assert env.action_space.contains(a)
            obs,_,_,_,info=env.step(a)
            offsets.append(np.linalg.norm(env.sat[:3]))
        assert max(offsets)<30
        assert info['fuel_left']>0 and info['pulses']==150
        agent.reset()
        np.testing.assert_array_equal(agent.act(np.array([0,0,0,0,0,0,1])),
                                      PreventiveController(cfg).act(np.array([0,0,0,0,0,0,1])))
    finally:env.close()


def test_slot_recovery_reduces_offset_with_sparse_burns():
    cfg=load_config({'max_steps':200,'threats':{'rate_per_step':0}})
    env=Member2Env(cfg)
    agent=SlotController(cfg)
    try:
        env.reset(seed=0)
        env.sat[:3]=[500,0,0]
        obs=env._obs()
        burns=0
        for _ in range(200):
            action=agent.act(obs)
            assert env.action_space.contains(action)
            burns+=int(np.linalg.norm(action[:3])>0)
            obs,_,_,_,info=env.step(action)
        assert np.linalg.norm(env.sat[:3])<250
        assert env.dv_used<10
        assert burns<30
        assert not info['collision']
    finally:env.close()


def test_adaptive_energy_uses_prior_estimates_and_reports_actual_cost():
    cfg=load_config({'max_steps':4,'threats':{'rate_per_step':0}})
    policy=AdaptiveEnergyPolicy(high_energy_j=80)
    env=Member2Env(cfg,sensor_energy_policy=policy,shield_enabled=False)
    try:
        env.reset(seed=0)
        _,_,_,_,info=env.step(np.array([0,0,0,1]))
        assert info['pulse_energy_j']==10
        env.tracks=[Track(1,np.array([100.,0,0]),np.array([-20.,0,0]),np.eye(6))]
        _,_,_,_,info=env.step(np.array([0,0,0,1]))
        assert info['pulse_energy_j']==80 and info['sensor_energy_j']==90
        env.reset(seed=0)
        _,_,_,_,info=env.step(np.array([0,0,0,1]))
        assert info['pulse_energy_j']==10 and info['sensor_energy_j']==10
    finally:env.close()
