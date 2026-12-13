"""Multi-agent RL: parameter-shared PPO (MAPPO-style, decentralised execution) on the fleet world.

Every satellite in every world is one "agent slot" of an SB3 VecEnv, and all of them share one
policy network (parameter sharing, as in MAPPO / IPPO). Three things make it multi-agent rather
than N copies of single-agent PPO:

  * cooperative reward   r_i' = (1 - BETA) r_i + BETA * mean_j r_j   (a teammate's collision hurts everyone)
  * communication        shared sensing: every radar detection is broadcast to the fleet, pulses staggered
  * interaction          the satellites fly crossing orbits, so each is an obstacle to its neighbours
                         (a collision destroys both); right of way assigns opposite along-track roles

Decentralised execution: at run time each satellite acts only on its own observation (which already
contains the tracks its teammates shared), so the trained policy drops into the app like any other.

    python -m agents.marl --steps 1500000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnv

from fleet.world import FleetWorld

BETA = 0.3
SATS_PER_WORLD = 4


class FleetVecEnv(VecEnv):
    """n_worlds x sats_per_world satellites as one VecEnv. A satellite that collides or reaches the
    horizon respawns at its slot on its own; the world and the other satellites carry on."""

    def __init__(self, n_worlds=2, sats=SATS_PER_WORLD, seed=0, beta=BETA, shared_sensing=True):
        self.worlds = [FleetWorld(["continuous"] * sats, seed=seed + 1000 * k, shared_sensing=shared_sensing)
                       for k in range(n_worlds)]
        self.sats, self.beta = sats, beta
        env0 = self.worlds[0].envs[0]
        super().__init__(n_worlds * sats, env0.observation_space, env0.action_space)
        self._actions = None
        self._seed = seed
        self._ep_ret = np.zeros(self.num_envs)
        self._ep_len = np.zeros(self.num_envs, int)

    def reset(self):
        obs = []
        for k, w in enumerate(self.worlds):
            obs += w.reset(seed=self._seed + 100_000 * k)
        self._ep_ret[:] = 0
        self._ep_len[:] = 0
        return np.array(obs, dtype=np.float32)

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        obs, rews, dones, infos = [], [], [], []
        for k, w in enumerate(self.worlds):
            acts = self._actions[k * self.sats:(k + 1) * self.sats]
            res = w.step(list(acts))
            r = np.array([x[1] for x in res], float)
            team = (1 - self.beta) * r + self.beta * r.mean()
            for i, (o, _, term, trunc, info) in enumerate(res):
                j = k * self.sats + i
                self._ep_ret[j] += r[i]
                self._ep_len[j] += 1
                info = dict(info)
                done = term or trunc
                if done:
                    info["terminal_observation"] = o
                    info["TimeLimit.truncated"] = bool(trunc and not term)
                    info["raw_return"] = float(self._ep_ret[j])
                    self._ep_ret[j], self._ep_len[j] = 0, 0
                    o = w.reset_sat(i)
                obs.append(o)
                rews.append(team[i])
                dones.append(done)
                infos.append(info)
        return np.array(obs, dtype=np.float32), np.array(rews, dtype=np.float32), np.array(dones), infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.worlds[0].envs[0], attr_name)] * len(self._idx(indices))

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [None] * len(self._idx(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._idx(indices))

    def seed(self, seed=None):
        self._seed = seed or 0
        return [seed] * self.num_envs

    def _idx(self, indices):
        if indices is None:
            return range(self.num_envs)
        return [indices] if isinstance(indices, int) else indices


def train(steps=1_500_000, seed=0, out="models/zoo", threads=4, n_worlds=2):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
    torch.set_num_threads(threads)
    run = Path(out) / "marl"
    (run / "monitor").mkdir(parents=True, exist_ok=True)
    venv = VecMonitor(FleetVecEnv(n_worlds, seed=seed), str(run / "monitor" / "fleet"),
                      info_keywords=("collision", "raw_return"))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
    lin = lambda v: (lambda p: v * p)
    model = PPO("MlpPolicy", venv, learning_rate=lin(3e-4), n_steps=1024, batch_size=512, n_epochs=10, gamma=0.99,
                gae_lambda=0.95, clip_range=0.2, seed=seed, verbose=0,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])))
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=CheckpointCallback(250_000, str(run / "ckpt"), name_prefix="marl",
                                                                   save_vecnormalize=True))
    model.save(run / "final_model")
    venv.save(str(run / "vecnormalize.pkl"))
    (run / "train_info.json").write_text(json.dumps(dict(
        algo="marl", name="MAPPO (multi-agent)", steps_done=int(model.num_timesteps), budget=steps,
        seconds=time.time() - t0, n_envs=venv.num_envs, kind="continuous", beta=BETA, sats_per_world=SATS_PER_WORLD)))
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1_500_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--worlds", type=int, default=2)
    a = ap.parse_args()
    train(a.steps, a.seed, n_worlds=a.worlds)
