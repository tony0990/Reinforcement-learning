import gymnasium as gym

class FuelLimit(gym.Wrapper):
    def __init__(self, env, penalty=50.0):
        super().__init__(env)
        self.penalty = penalty

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        if info["fuel_left"] <= 1e-6 and not term:
            term, r = True, r - self.penalty
            info["fuel_empty"] = True
        return obs, r, term, trunc, info