"""Optional bounded manoeuvring policy for unknown or late-acquired threats.

The policy tracks a small periodic reference using only the satellite state
in the public observation. It spends fuel continuously; the existing shield
still reviews every proposal. This is a separate policy, not a learned agent.
"""
from dataclasses import dataclass

import numpy as np

from env.dynamics import cw_stm, mean_motion


@dataclass(frozen=True)
class PreventiveConfig:
    radius_m: float = 10.0
    period_s: float = 40.0
    position_gain: float = 0.2
    pulse_period: int = 1

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in (self.radius_m,self.period_s,self.position_gain)):
            raise ValueError('Reference size, period and feedback gain must be positive')
        if self.pulse_period < 1 or int(self.pulse_period) != self.pulse_period:
            raise ValueError('pulse_period must be a positive integer')


class PreventiveController:
    name = 'preventive_controller'

    def __init__(self, env_config, config=None):
        self.config = config or PreventiveConfig()
        self.dt = float(env_config['dt'])
        self.max_dv = float(env_config['max_dv_per_step'])
        self.stm = cw_stm(mean_motion(env_config['altitude_km']*1e3),self.dt)
        self.reset()

    def reset(self, seed=None):
        self.k=0

    def act(self, obs, info=None):
        obs=np.asarray(obs,float)
        if obs.ndim != 1 or obs.size < 7 or not np.all(np.isfinite(obs[:7])):
            raise ValueError('Expected a finite OrbitEnv observation')
        sat=np.concatenate((obs[:3]*1000,obs[3:6]))
        c=self.config
        t=(self.k+1)*self.dt
        omega=2*np.pi/c.period_s
        target_pos=np.array([c.radius_m*(np.cos(omega*t)-1),0.,c.radius_m*np.sin(omega*t)])
        target_vel=np.array([-c.radius_m*omega*np.sin(omega*t),0.,c.radius_m*omega*np.cos(omega*t)])
        free=self.stm@sat
        desired_vel=target_vel+c.position_gain*(target_pos-free[:3])
        dv=np.linalg.solve(self.stm[3:,3:],desired_vel-free[3:])
        a=np.zeros(4,np.float32)
        a[:3]=np.clip(dv/self.max_dv,-1,1) if obs[6] > 0 else 0
        a[3]=1 if self.k%c.pulse_period==0 else -1
        self.k+=1
        return a
