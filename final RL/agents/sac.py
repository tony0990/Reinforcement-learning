"""Train a SAC agent on OrbitEnv (Member 5).
 
python -m agents.sac --steps 20000 --tag smoke_sac
python -m agents.sac --steps 100000 --dv-penalty 1.0 --tag sac_pen1
python -m agents.sac --steps 100000 --dv-penalty 0.5 --tag sac_pen05
python -m agents.sac --steps 150000 --auto-pulse 0 --tag sac_manual   # the agent chooses the pulse itself
python -m agents.sac --steps 150000 --gate --tag sac_gate              # burn gate: no thrust unless a tracked threat is dangerous
"""
import argparse
import os
 
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from agents.common import make_orbit_env
from wrappers.auto_pulse import AutoPulse
from wrappers.dv_penalty import DvPenalty
from wrappers.dv_scale import DvScale
from wrappers.reward_scale import RewardScale
 
 
def make_env(config, seed=0, reward="default", reward_scale=1.0, features=True,
             dv_scale=1.0, auto_pulse=5, dv_penalty=0.0, gate=False):
    env = make_orbit_env(config, reward, features=features, gate=gate)
    if dv_scale != 1.0:
        env = DvScale(env, dv_scale)
    if auto_pulse:
        env = AutoPulse(env, auto_pulse)
    env = Monitor(env)                       # records the raw reward (no shaping)
    if dv_penalty:
        env = DvPenalty(env, dv_penalty)     # training only
    if reward_scale != 1.0:
        env = RewardScale(env, reward_scale)
    env.reset(seed=seed)
    return env
 
 
def train(config="configs/easy.yaml", steps=100_000, lr=3e-4, gamma=0.99, net=(256, 256),
          seed=0, reward="default", features=True, tag="sac", dv_scale=1.0,
          auto_pulse=5, dv_penalty=0.0, gate=False):
    env = make_env(config, seed, reward=reward, reward_scale=0.1, features=features,
                   dv_scale=dv_scale, auto_pulse=auto_pulse, dv_penalty=dv_penalty, gate=gate)
    eval_env = make_env(config, 999, reward=reward, features=features,
                        dv_scale=dv_scale, auto_pulse=auto_pulse, gate=gate)
    callbacks = CallbackList([
        EvalCallback(eval_env, best_model_save_path=f"models/{tag}_best",
                     eval_freq=10_000, n_eval_episodes=10, deterministic=True),
        CheckpointCallback(save_freq=10_000, save_path=f"models/{tag}_ckpt", name_prefix=tag),
    ])
    model = SAC("MlpPolicy", env, learning_rate=lr, gamma=gamma, seed=seed, verbose=1,
                buffer_size=100_000, learning_starts=5_000, batch_size=256,
                ent_coef="auto_0.1",
                policy_kwargs=dict(net_arch=list(net)), tensorboard_log="tb")
    model.learn(total_timesteps=steps, tb_log_name=tag, callback=callbacks)
    model.save(f"models/{tag}")
    return model
 
 
def evaluate(model, config="configs/easy.yaml", episodes=50, seed=100000,
             reward="default", features=True, dv_scale=1.0, auto_pulse=5, gate=False):
    env = make_env(config, seed, reward=reward, features=features,
                   dv_scale=dv_scale, auto_pulse=auto_pulse, gate=gate)
    cols = fuel_out = 0
    dvs, rets, lens, pulses = [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total, dv = False, 0.0, 0.0
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            total += r
            dv += info["dv"]
            done = term or trunc
        cols += int(info["collision"])
        fuel_out += int(info.get("fuel_empty", False))
        dvs.append(dv); rets.append(total)
        lens.append(env.unwrapped.steps); pulses.append(info["pulses"])
    print(f"collision {cols/episodes:.2f} | fuel-empty {fuel_out/episodes:.2f} | "
          f"return {np.mean(rets):.1f} | dv {np.mean(dvs):.1f} m/s | "
          f"ep len {np.mean(lens):.0f} | pulses {np.mean(pulses):.0f}")
    return rets
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/easy.yaml")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward", choices=["default", "v1"], default="v1")
    ap.add_argument("--no-features", action="store_true")
    ap.add_argument("--dv-scale", type=float, default=1.0)
    ap.add_argument("--auto-pulse", type=int, default=5, help="0 = the agent chooses pulses itself")
    ap.add_argument("--dv-penalty", type=float, default=0.0, help="extra training-only penalty per m/s of dv")
    ap.add_argument("--gate", action="store_true", help="burn gate: zero thrust unless a tracked threat is dangerous")
    ap.add_argument("--tag", default="sac")
    a = ap.parse_args()
    feats = not a.no_features
    model = train(a.config, a.steps, seed=a.seed, reward=a.reward, features=feats, tag=a.tag,
                  dv_scale=a.dv_scale, auto_pulse=a.auto_pulse, dv_penalty=a.dv_penalty, gate=a.gate)
    print("--- last model ---")
    evaluate(model, a.config, reward=a.reward, features=feats,
             dv_scale=a.dv_scale, auto_pulse=a.auto_pulse, gate=a.gate)
    best_path = f"models/{a.tag}_best/best_model.zip"
    if os.path.exists(best_path):
        print("--- best model (by eval reward) ---")
        evaluate(SAC.load(best_path), a.config, reward=a.reward, features=feats,
                 dv_scale=a.dv_scale, auto_pulse=a.auto_pulse, gate=a.gate)
 
