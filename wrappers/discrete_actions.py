"""Discrete action wrapper for OrbitEnv (Member 5), so DQN can be used.
 
DQN only works with a finite list of choices, but OrbitEnv takes a continuous action
Box(-1, 1, (4,)): dv on x/y/z and a pulse flag. This wrapper exposes Discrete(20):
 
    0        coast (no burn, no pulse)
    1..18    burn: strength (low / medium / high) x direction (+x, -x, +y, -y, +z, -z)
    19       sensing pulse (no burn)
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
 
DIRECTIONS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
STRENGTHS = [0.25, 0.5, 1.0]   # fraction of max_dv_per_step: low, medium, high
 
 
class DiscreteActions(gym.ActionWrapper):
    def __init__(self, env, strengths=STRENGTHS, directions=DIRECTIONS):
        super().__init__(env)
        self.table = [np.array([0, 0, 0, -1.0], dtype=np.float32)]            # coast
        for s in strengths:
            for d in directions:
                self.table.append(np.array([*(s * np.array(d)), -1.0], dtype=np.float32))
        self.table.append(np.array([0, 0, 0, 1.0], dtype=np.float32))         # pulse
        self.action_space = spaces.Discrete(len(self.table))
 
    def action(self, act):
        return self.table[int(act)].copy()
 
