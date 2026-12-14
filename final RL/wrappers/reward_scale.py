import gymnasium as gym

class RewardScale(gym.RewardWrapper):
    def __init__(self, env, scale=0.1):
        super().__init__(env)
        self.scale = scale
    def reward(self, r):
        return r * self.scale