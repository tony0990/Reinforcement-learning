"""Recurrent PPO (LSTM) agent (Member 4), from sb3-contrib.

The environment is partially observable: a threat only appears in the observation after a pulse
and is then dead-reckoned. An LSTM can remember what it saw instead of relying on the last slots.
"""
from __future__ import annotations

import torch.nn as nn
from sb3_contrib import RecurrentPPO

from agents.ppo import linear_schedule

DEFAULT_HPARAMS = dict(
    learning_rate=linear_schedule(3e-4),
    n_steps=256,            # = the sequence length the LSTM is trained on (truncated BPTT)
    batch_size=256,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.005,
    vf_coef=0.5,
    max_grad_norm=0.5,
)

DEFAULT_POLICY_KWARGS = dict(
    lstm_hidden_size=128,
    n_lstm_layers=1,
    shared_lstm=False,          # separate LSTMs for actor and critic ...
    enable_critic_lstm=True,    # ... so the value function also sees the history
    net_arch=dict(pi=[64], vf=[64]),
    activation_fn=nn.Tanh,
    log_std_init=-1.0,
)


def make_recurrent_ppo(venv, tensorboard_log=None, seed=None, device="auto", policy_kwargs=None, **hparams):
    kw = {**DEFAULT_HPARAMS, **hparams}
    pk = {**DEFAULT_POLICY_KWARGS, **(policy_kwargs or {})}
    return RecurrentPPO("MlpLstmPolicy", venv, policy_kwargs=pk, tensorboard_log=tensorboard_log,
                        seed=seed, device=device, verbose=0, **kw)


def load_recurrent_ppo(path, venv=None, device="auto") -> RecurrentPPO:
    return RecurrentPPO.load(path, env=venv, device=device)
