"""Independent regression cases discovered during the logic audit."""
import numpy as np
import pytest

from env.dynamics import cw_stm, swept_miss
from env.interfaces import Track
from member2 import Member2Env
from safety import SafetyShield


def cw_minimum(n, sat, pos, vel, action):
    after=sat.copy();after[3:]+=action[:3]
    best=float('inf')
    for k in range(12):
        a=cw_stm(n,k)@after;b=cw_stm(n,k+1)@after
        best=min(best,swept_miss(pos+vel*k-a[:3],pos+vel*(k+1)-b[:3]))
    return best


def test_orbit_guard_rejects_false_safe_linear_prediction():
    env=Member2Env({'threats':{'rate_per_step':0}})
    sat=np.array([0.,0,0,0,100.,0])
    pos=np.array([7.,101000.,0]);vel=np.array([0.,-10000.,0])
    cov=np.diag([.01]*3+[.0001]*3)
    state=dict(sat=sat,fuel=10.,tracks=[Track(1,pos,vel,cov)])
    coast=np.array([0.,0,0,-1])
    assert cw_minimum(env.n,sat,pos,vel,coast) < 5.3
    assert SafetyShield().filter(state,coast)[0] == 0  # reproduces the old linear-only decision
    action=env.member2_shield.filter(state,coast)
    assert env.member2_shield.last_status == 'overridden_safe'
    assert np.linalg.norm(action[:3]) > 0
    assert cw_minimum(env.n,sat,pos,vel,action) > 5.5


def test_reward_station_keeping_does_not_treat_velocity_as_metres():
    from orbit_rl_member3_repo_branch.rewards import OrbitReward, RewardConfig
    cfg=RewardConfig.for_orbit_env({'max_steps':100,'dt':1,'sat_radius_m':5,
                                  'safety_ellipsoid_m':[200,1000,200]})
    reward=OrbitReward(cfg)
    a=dict(sat=np.array([0.,0,0,0,0,0]),t=1)
    b=dict(sat=np.array([0.,0,0,0,100,0]),t=1)
    info=dict(dv=0.,collision=False,min_miss=np.inf,pulses=0)
    reward(a,[0,0,0,-1],a,info)
    first=reward.last_components['station_keeping']
    reward(b,[0,0,0,-1],b,info)
    assert reward.last_components['station_keeping'] == pytest.approx(first)
