"""Deadband return-to-slot proposals, reviewed by the existing safety shield."""
from dataclasses import dataclass

import numpy as np

from env.dynamics import cw_stm, mean_motion


@dataclass(frozen=True)
class SlotConfig:
    return_time_s: float = 200.0
    position_deadband_m: float = 150.0
    velocity_deadband_mps: float = 0.2
    max_recovery_dv_mps: float = 0.5
    pulse_period: int = 1

    def __post_init__(self):
        values=(self.return_time_s,self.position_deadband_m,
                self.velocity_deadband_mps,self.max_recovery_dv_mps)
        if any(not np.isfinite(x) or x <= 0 for x in values):
            raise ValueError('Recovery parameters must be finite and positive')
        if self.pulse_period < 1 or int(self.pulse_period) != self.pulse_period:
            raise ValueError('pulse_period must be a positive integer')


class SlotController:
    """Use public state only; coast inside a deadband to avoid small repeated burns.

    This proposes recovery, not avoidance: Member2Env's shield remains responsible
    for reviewing every action against all currently available estimated tracks.
    """
    name='slot_controller'

    def __init__(self,env_config,config=None):
        self.config=config or SlotConfig()
        self.max_dv=float(env_config['max_dv_per_step'])
        self.stm=cw_stm(mean_motion(env_config['altitude_km']*1e3),env_config['dt'])
        self.reset()

    def reset(self,seed=None):
        self.k=0

    def act(self,obs,info=None):
        obs=np.asarray(obs,float)
        if obs.ndim != 1 or obs.size < 7 or not np.all(np.isfinite(obs[:7])):
            raise ValueError('Expected a finite OrbitEnv observation')
        sat=np.concatenate((obs[:3]*1000,obs[3:6]))
        free=self.stm@sat
        c=self.config
        target=(-free[:3]/c.return_time_s if np.linalg.norm(free[:3])>c.position_deadband_m
                else np.zeros(3))
        dv=np.linalg.solve(self.stm[3:,3:],target-free[3:])
        size=float(np.linalg.norm(dv))
        action=np.zeros(4,np.float32)
        if size>c.velocity_deadband_mps and obs[6]>0:
            dv*=min(1.,c.max_recovery_dv_mps/size)
            action[:3]=np.clip(dv/self.max_dv,-1,1)
        action[3]=1 if self.k%c.pulse_period==0 else -1
        self.k+=1
        return action
