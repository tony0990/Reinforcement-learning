"""Train the deep RL agents on the shared fleet environment (fleet/common.py), one recipe for all.

    python -m agents.zoo --algo ppo     Proximal Policy Optimization         (on-policy, actor-critic, clipped)
    python -m agents.zoo --algo a2c     Advantage Actor-Critic               (on-policy, synchronous)
    python -m agents.zoo --algo rppo    Recurrent PPO with an LSTM           (memory for partial observability)
    python -m agents.zoo --algo sac     Soft Actor-Critic                    (off-policy, max-entropy, continuous)
    python -m agents.zoo --algo dqn     Deep Q-Network                       (off-policy, value-based, discrete)

Every run trains until the evaluation return stops improving (early stop) or the step budget ends,
and writes models/zoo/<algo>/: best_model.zip, vecnormalize.pkl, monitor CSVs, evaluations.npz.
"""
from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from fleet.common import make_env

KIND = {"ppo": "continuous", "a2c": "continuous", "rppo": "continuous", "sac": "continuous", "dqn": "discrete"}
BUDGET = {"ppo": 4_000_000, "a2c": 4_000_000, "rppo": 2_000_000, "sac": 500_000, "dqn": 2_000_000}
N_ENVS = {"ppo": 8, "a2c": 8, "rppo": 8, "sac": 4, "dqn": 4}
EVAL_EVERY = {"ppo": 100_000, "a2c": 100_000, "rppo": 80_000, "sac": 20_000, "dqn": 50_000}
NAMES = {"ppo": "PPO", "a2c": "A2C (Actor-Critic)", "rppo": "Recurrent PPO (LSTM)", "sac": "SAC", "dqn": "DQN",
         "qlearning": "Q-learning", "sarsa": "SARSA", "marl": "MAPPO (multi-agent)"}


def _thunk(kind, log_file, seed):
    from stable_baselines3.common.monitor import Monitor
    env = make_env(kind, seed=seed)
    return Monitor(env, log_file, info_keywords=("collision",))


def vec_env(algo, n, seed, log_dir=None, training=True, prefix="env"):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    thunks = [partial(_thunk, KIND[algo], None if log_dir is None else str(Path(log_dir) / f"{prefix}_{i}"), seed + i)
              for i in range(n)]
    venv = DummyVecEnv(thunks)
    venv.seed(seed)
    # reward normalisation for everything except SAC (its entropy temperature is tuned to the raw scale);
    # DQN without it saw raw -100 crash penalties, its Q-targets blew up and it never learned to dodge
    return VecNormalize(venv, norm_obs=True, norm_reward=algo != "sac" and training, clip_obs=10.0,
                        gamma=0.99, training=training)


def MODEL_CLASS(algo):
    from stable_baselines3 import A2C, DQN, PPO, SAC
    if algo == "rppo":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO
    return {"ppo": PPO, "a2c": A2C, "sac": SAC, "dqn": DQN}[algo]


def build(algo, env, seed):
    from stable_baselines3 import A2C, DQN, PPO, SAC
    lin = lambda v: (lambda p: v * p)                     # linear decay to 0
    net = dict(net_arch=[256, 256])
    if algo == "ppo":
        return PPO("MlpPolicy", env, learning_rate=lin(3e-4), n_steps=1024, batch_size=512, n_epochs=10,
                   gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, seed=seed, verbose=0,
                   policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])))
    if algo == "a2c":
        return A2C("MlpPolicy", env, learning_rate=lin(5e-4), n_steps=16, gamma=0.99, gae_lambda=0.95,
                   ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, seed=seed, verbose=0,
                   policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])))
    if algo == "rppo":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO("MlpLstmPolicy", env, learning_rate=lin(3e-4), n_steps=256, batch_size=512, n_epochs=8,
                            gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, seed=seed, verbose=0,
                            policy_kwargs=dict(lstm_hidden_size=128, net_arch=dict(pi=[128], vf=[128])))
    if algo == "sac":
        # 4 envs, 2 updates per vector step: 0.5 gradient updates per environment step, on the GPU
        return SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=400_000, learning_starts=10_000, batch_size=256,
                   gamma=0.99, tau=0.005, train_freq=1, gradient_steps=2, ent_coef="auto", seed=seed, verbose=0,
                   policy_kwargs=net, device="cuda" if torch.cuda.is_available() else "cpu")
    if algo == "dqn":
        return DQN("MlpPolicy", env, learning_rate=lin(1e-4), buffer_size=300_000, learning_starts=20_000,
                   batch_size=256, gamma=0.98, train_freq=4, gradient_steps=2, target_update_interval=2_000,
                   exploration_fraction=0.15, exploration_final_eps=0.02, max_grad_norm=10, seed=seed, verbose=0,
                   policy_kwargs=net)
    raise ValueError(algo)


def _save_norm_on_best(path):
    """Saves the normalisation statistics that belong to best_model.zip (they keep moving after it)."""
    from stable_baselines3.common.callbacks import BaseCallback

    class SaveNorm(BaseCallback):
        def _on_step(self):
            self.model.get_vec_normalize_env().save(str(path))
            return True
    return SaveNorm()


def train(algo, steps=None, seed=0, out="models/zoo", threads=3, resume=False):
    """resume: continue final_model for `steps` more steps (new monitor files and eval log; best_model is
    replaced only by an evaluation that beats every earlier one)."""
    from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
    from stable_baselines3.common.vec_env import VecNormalize
    torch.set_num_threads(threads)
    steps = steps or BUDGET[algo]
    run = Path(out) / algo
    run.mkdir(parents=True, exist_ok=True)
    prev = json.loads((run / "train_info.json").read_text()) if resume else None
    part = f"resume{sum(1 for _ in run.glob('resume*_eval'))}" if resume else None
    env = vec_env(algo, N_ENVS[algo], seed * 1000 + 17 + (7 if resume else 0), log_dir=run / "monitor",
                  prefix=part or "env")
    if resume:
        env = VecNormalize.load(str(run / "vecnormalize.pkl"), env.venv)
    eval_env = vec_env(algo, 1, 900_000, training=False)
    stop = StopTrainingOnNoModelImprovement(max_no_improvement_evals=10, min_evals=12, verbose=1)
    every = max(EVAL_EVERY[algo] // N_ENVS[algo], 1)
    cb = EvalCallback(eval_env, best_model_save_path=str(run), log_path=str(run / f"{part}_eval" if resume else run),
                      eval_freq=every, n_eval_episodes=20, deterministic=True, callback_after_eval=stop, verbose=1,
                      callback_on_new_best=_save_norm_on_best(run / "best_vecnormalize.pkl"))
    if resume:
        import numpy as np
        old = np.load(run / "evaluations.npz")["results"].mean(1)
        cb.best_mean_reward = float(old.max())                 # only a better model replaces best_model.zip
        model = MODEL_CLASS(algo).load(run / "final_model", env=env, device="auto")
        steps_before = model.num_timesteps
    else:
        model = build(algo, env, seed)
        steps_before = 0
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=cb, reset_num_timesteps=not resume)
    model.save(run / "final_model")
    env.save(str(run / "vecnormalize.pkl"))
    (run / "train_info.json").write_text(json.dumps(dict(
        algo=algo, name=NAMES[algo], steps_done=int(model.num_timesteps),
        budget=steps + (prev["budget"] if prev else 0), seconds=time.time() - t0 + (prev["seconds"] if prev else 0),
        n_envs=N_ENVS[algo], kind=KIND[algo], early_stopped=bool(model.num_timesteps - steps_before < steps),
        resumed=(prev.get("resumed", 0) + 1) if prev else 0)))
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=list(KIND), required=True)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/zoo")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--resume", action="store_true", help="continue final_model for --steps more steps")
    a = ap.parse_args()
    train(a.algo, a.steps, a.seed, a.out, a.threads, a.resume)
