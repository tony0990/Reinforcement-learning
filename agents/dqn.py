"""Train a DQN agent on OrbitEnv (Member 5).
 
python -m agents.dqn                              # train on the easy config
python -m agents.dqn --steps 200000 --config configs/default.yaml
"""
import argparse
 
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
 
from agents.common import make_orbit_env
from wrappers.discrete_actions import DiscreteActions
 
 
AUTO_PULSE = 5   # a pulse every 5 steps on top of the chosen action (0 = agent must choose pulses itself)
 
 
def make_env(config, seed=0, auto_pulse=AUTO_PULSE, reward="default"):
    env = Monitor(DiscreteActions(make_orbit_env(config, reward), auto_pulse_every=auto_pulse))   # Monitor records the episode reward for logging
    env.reset(seed=seed)
    return env
 
 
def train(config="configs/easy.yaml", steps=50_000, lr=1e-4, gamma=0.99, net=(128, 128),
          seed=0, save="models/dqn", reward="default"):
    env = make_env(config, seed, reward=reward)
    model = DQN("MlpPolicy", env, learning_rate=lr, gamma=gamma, seed=seed, verbose=1,
                buffer_size=100_000, learning_starts=1_000, batch_size=64,
                exploration_fraction=0.3, policy_kwargs=dict(net_arch=list(net)))
    model.learn(total_timesteps=steps)
    model.save(save)
    return model
 
 
def evaluate(model, config="configs/easy.yaml", episodes=5, seed=100, reward="default"):
    env = make_env(config, seed, reward=reward)
    returns = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total, dv_total = False, 0.0, 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            total += r
            dv_total += info['dv']   # info['dv'] is the burn of ONE step, so add them up
            done = term or trunc
        returns.append(total)
        print(f"episode {ep}: return {total:.2f}, total dv {dv_total:.1f} m/s, fuel left {info['fuel_left']:.2f} kg, pulses {info['pulses']}, collision {info['collision']}")
    return returns
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/easy.yaml")
    ap.add_argument("--steps", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward", choices=["default", "v1"], default="default", help="placeholder reward or Member 3's reward v1")
    args = ap.parse_args()
    model = train(args.config, args.steps, seed=args.seed, reward=args.reward)
    evaluate(model, args.config, reward=args.reward)
 
