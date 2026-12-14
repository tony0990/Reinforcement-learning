import gymnasium as gym
import numpy as np


class DvScale(gym.ActionWrapper):
    """Scales the burn part of the action (x/y/z); the pulse flag is untouched."""

    def __init__(self, env, scale=0.3):
        super().__init__(env)
        self.scale = scale

    def action(self, a):
        a = np.array(a, dtype=np.float32)
        a[:3] *= self.scale
        return a