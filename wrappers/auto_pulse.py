import gymnasium as gym
import numpy as np
from gymnasium import spaces


class AutoPulse(gym.ActionWrapper):
    """The agent controls only dv (3 dims); a sensing pulse fires every `every` steps (same as DQN)."""

    def __init__(self, env, every=5):
        super().__init__(env)
        self.every, self._n = every, 0
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)

    def reset(self, **kw):
        self._n = 0
        return super().reset(**kw)

    def action(self, a):
        self._n += 1
        pulse = 1.0 if self._n % self.every == 0 else -1.0
        return np.array([*a, pulse], np.float32)