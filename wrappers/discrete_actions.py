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


def build_table(strengths=STRENGTHS, directions=DIRECTIONS):
    """The list of env actions: coast, every strength x direction burn, then the pulse."""
    table = [np.array([0, 0, 0, -1.0], dtype=np.float32)]                     # coast
    for s in strengths:
        for d in directions:
            table.append(np.array([*(s * np.array(d)), -1.0], dtype=np.float32))
    table.append(np.array([0, 0, 0, 1.0], dtype=np.float32))                  # pulse
    return table


def make_action_map(auto_pulse_every=0, strengths=STRENGTHS, directions=DIRECTIONS):
    """int -> env action, for code that loads a saved DQN without this wrapper
    (e.g. Member 3's evaluator: SB3Adapter(..., action_map=make_action_map(5)))."""
    table, count = build_table(strengths, directions), [0]

    def to_action(i):
        a = table[int(i)].copy()
        count[0] += 1
        if auto_pulse_every and count[0] % auto_pulse_every == 0:
            a[3] = 1.0
        return a
    return to_action


class DiscreteActions(gym.ActionWrapper):
    def __init__(self, env, strengths=STRENGTHS, directions=DIRECTIONS, auto_pulse_every=0):
        super().__init__(env)
        self.auto_pulse_every, self._n = auto_pulse_every, 0   # >0: also pulse every N steps
        self.table = build_table(strengths, directions)
        self.action_space = spaces.Discrete(len(self.table))

    def reset(self, **kw):
        self._n = 0
        return super().reset(**kw)

    def action(self, act):
        a = self.table[int(act)].copy()
        self._n += 1
        if self.auto_pulse_every and self._n % self.auto_pulse_every == 0:
            a[3] = 1.0
        return a