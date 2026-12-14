"""Load a trained agent together with its normalisation statistics (Member 4).

A model is useless without the VecNormalize stats it was trained with (it never saw raw
observations). train.py therefore saves them as a pair, and this is the one place that loads them:

    model.zip           + vecnormalize.pkl          (end of training)
    best_model.zip      + best_vecnormalize.pkl     (best fixed-seed evaluation during training)

    agent = load_agent("runs/ppo_curr", which="best")
    action, state = agent.act(raw_obs, state, episode_start)      # raw OrbitEnv observation in
    evaluate(agent.model, agent.env, n_episodes=50)               # or hand them to training.evaluation

For Member 3's evaluation suite: `agent.act` takes the RAW observation from OrbitEnv and does the
normalisation itself, so it can be used like any other agent.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from training.components import find_member3
from training.dodge import GATE_HORIZON_S, GATE_RADIUS_M, add_features, gate_action
from training.envs import build_eval_env


@dataclass
class LoadedAgent:
    model: object
    env: VecNormalize           # frozen stats, norm_reward off; also usable as the evaluation env
    algo: str
    components: dict | None = None

    def act(self, raw_obs, state=None, episode_start=None, deterministic=True):
        """raw_obs: one OrbitEnv observation (63,) or a batch (n, 63). Returns (action, lstm_state).
        Adds the threat features and applies the burn gate exactly as in training."""
        raw = np.atleast_2d(np.asarray(raw_obs, dtype=np.float32))
        comp = self.components or {}
        range_m = float(self.env.get_attr("cfg")[0]["sensor_range_m"])
        radius = comp.get("gate_radius") or GATE_RADIUS_M
        horizon = comp.get("gate_horizon") or GATE_HORIZON_S
        obs = raw
        if comp.get("threat_features"):
            obs = np.stack([add_features(o, range_m, radius, horizon) for o in raw])
        obs = self.env.normalize_obs(obs)
        if episode_start is None:
            episode_start = np.ones((obs.shape[0],), dtype=bool)
        action, state = self.model.predict(obs, state=state, episode_start=episode_start, deterministic=deterministic)
        if comp.get("burn_gate"):
            action = np.stack([gate_action(a, o, range_m, radius, horizon) for a, o in zip(action, raw)])
        return (action[0] if np.ndim(raw_obs) == 1 else action), state


def components_from_args(args: dict) -> dict:
    keys = ("reward", "reward_kwargs", "sensor", "sensor_kwargs", "tracker", "tracker_kwargs",
            "shield", "shield_kwargs", "extra_path",
            "burn_gate", "threat_features", "gate_radius", "gate_horizon")
    comps = {k: args.get(k) for k in keys}
    if comps.get("reward") == "member3":
        found = find_member3()
        if found and found not in (comps.get("extra_path") or []):
            comps["extra_path"] = list(comps.get("extra_path") or []) + [found]
    return comps


def load_agent(run_dir, which="final", config=None, components=None, device="cpu") -> LoadedAgent:
    """which = "final" (model.zip) or "best" (best_model.zip). `components` / `config` override what the
    run was trained with, e.g. to evaluate with a reference reward or on another config."""
    run = Path(run_dir)
    args = json.loads((run / "args.json").read_text())
    prefix = "best_" if which == "best" else ""
    model_path, stats_path = run / f"{prefix}model.zip", run / f"{prefix}vecnormalize.pkl"
    for f in (model_path, stats_path):
        if not f.exists():
            raise FileNotFoundError(f"{f} is missing: a model needs its normalisation stats, keep the pair together")
    comps = components or components_from_args(args)
    env = build_eval_env(config or args["eval_config"], comps, normalize=False)
    env = VecNormalize.load(str(stats_path), env)
    env.training, env.norm_reward = False, False
    if args["algo"] == "rppo":
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(model_path, env=env, device=device)
    else:
        model = PPO.load(model_path, env=env, device=device)
    return LoadedAgent(model, env, args["algo"], comps)
