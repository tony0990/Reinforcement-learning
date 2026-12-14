"""PPO agent (Member 4): continuous-thrust policy with Stable-Baselines3.

Action = Box(-1,1,4): dv on x/y/z and a pulse command (pulse fires when action[3] > 0).
"""
from __future__ import annotations

import torch.nn as nn
from stable_baselines3 import PPO


def linear_schedule(initial: float):
    """SB3 passes progress_remaining going 1 -> 0, so the learning rate decays linearly."""
    def f(progress_remaining: float) -> float:
        return progress_remaining * initial
    return f


DEFAULT_HPARAMS = dict(
    learning_rate=linear_schedule(3e-4),
    n_steps=512,            # per env; with 8 envs a rollout is 4096 steps
    batch_size=256,
    n_epochs=10,
    gamma=0.99,             # threats arrive in 10-15 steps, so a ~100-step horizon is plenty
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.005,
    vf_coef=0.5,
    max_grad_norm=0.5,
)

DEFAULT_POLICY_KWARGS = dict(
    net_arch=dict(pi=[128, 128], vf=[128, 128]),
    activation_fn=nn.Tanh,
    log_std_init=-1.0,      # start with std ~0.37, otherwise random thrust burns the tank in seconds
)


def make_ppo(venv, tensorboard_log=None, seed=None, device="auto", policy_kwargs=None, **hparams) -> PPO:
    kw = {**DEFAULT_HPARAMS, **hparams}
    pk = {**DEFAULT_POLICY_KWARGS, **(policy_kwargs or {})}
    return PPO("MlpPolicy", venv, policy_kwargs=pk, tensorboard_log=tensorboard_log,
               seed=seed, device=device, verbose=0, **kw)


def load_ppo(path, venv=None, device="auto") -> PPO:
    return PPO.load(path, env=venv, device=device)
