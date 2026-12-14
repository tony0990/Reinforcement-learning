import gymnasium as gym
import numpy as np
from gymnasium import spaces

F = 6            # features per slot
D_SAFE = 15.0

class MissFeatures(gym.ObservationWrapper):
    """Per slot: [tca/30, log10(miss+1)/4, burn_dir(3), need_dv/5].
    burn_dir is the unit direction in the Hill frame to burn along to increase the miss."""

    def __init__(self, env, head=7, d_safe=D_SAFE):
        super().__init__(env)
        u = env.unwrapped
        self.K, self.R, self.head, self.d_safe = u.K, u.cfg["sensor_range_m"], head, d_safe
        n = env.observation_space.shape[0]
        self.observation_space = spaces.Box(-np.inf, np.inf, (n + F * self.K,), np.float32)

    def observation(self, obs):
        f = np.zeros(F * self.K, np.float32)
        for k in range(self.K):
            o = self.head + 7 * k
            if obs[o + 6] < 0.5:
                continue
            p = obs[o:o+3].astype(np.float64) * self.R        # m  (threat - sat)
            v = obs[o+3:o+6].astype(np.float64) * 1e3         # m/s
            vv = float(v @ v)
            if vv < 1e-6:
                continue
            approaching = float(p @ v) < 0
            t = -float(p @ v) / vv if approaching else 0.0
            m = p + v * t                                      # relative position at closest approach
            miss = float(np.linalg.norm(m))
            if miss > 1e-3:
                mhat = m / miss
            else:                                              # dead-centre hit: any direction perpendicular to v
                e = np.zeros(3); e[int(np.argmin(np.abs(v)))] = 1.0
                a = np.cross(v, e); mhat = a / np.linalg.norm(a)
            need = max(self.d_safe - miss, 0.0) / max(t, 1.0) if approaching else 0.0
            f[F*k:F*k+F] = [min(t, 30) / 30, np.log10(miss + 1) / 4, *(-mhat), min(need, 20) / 5]
        return np.concatenate([obs, f]).astype(np.float32)