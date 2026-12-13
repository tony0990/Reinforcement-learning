"""Quick policy evaluation used for the learning curves (Member 4).

This is NOT Member 3's evaluation suite (that one runs every agent on fixed seeds with all the
report metrics). It only measures what Member 4 needs during training: survival, return, dv.
Works for PPO and RecurrentPPO alike (LSTM state is carried through the episode).
"""
from __future__ import annotations

import numpy as np


def evaluate(model, eval_env, n_episodes=20, seed=1000, deterministic=True) -> dict:
    """Run n_episodes on a 1-env VecEnv. The same `seed` gives the same episodes every time."""
    fuel0 = float(eval_env.get_attr("cfg")[0]["fuel_kg"])
    eval_env.seed(seed)
    obs = eval_env.reset()
    state, starts = None, np.ones((1,), dtype=bool)
    rows, cur = [], dict(ret=0.0, dv=0.0, n=0, min_miss=np.inf)
    while len(rows) < n_episodes:
        action, state = model.predict(obs, state=state, episode_start=starts, deterministic=deterministic)
        obs, rew, done, infos = eval_env.step(action)
        info = infos[0]
        cur["ret"] += float(rew[0])
        cur["dv"] += info["dv"]
        cur["n"] += 1
        cur["min_miss"] = min(cur["min_miss"], info["min_miss"])
        starts = done
        if done[0]:
            rows.append(dict(cur, collision=bool(info["collision"]), pulses=info["pulses"],
                             fuel_left=info["fuel_left"]))
            cur = dict(ret=0.0, dv=0.0, n=0, min_miss=np.inf)
    m = lambda k: float(np.mean([r[k] for r in rows]))
    # every number is per EPISODE (dv is the sum over all steps of the episode, not a per-step mean)
    return dict(survival_rate=1.0 - m("collision"), collision_rate=m("collision"), mean_return=m("ret"),
                mean_dv=m("dv"), mean_fuel_left_kg=m("fuel_left"), mean_fuel_left_frac=m("fuel_left") / fuel0,
                mean_pulses=m("pulses"), mean_len=m("n"), n_episodes=n_episodes)
