import gymnasium as gym


class DvPenalty(gym.Wrapper):
    """Training-only reward shaping: subtract coef * dv (m/s) from the reward every step."""

    def __init__(self, env, coef=1.0):
        super().__init__(env)
        self.coef = coef

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return obs, r - self.coef * info["dv"], term, trunc, info